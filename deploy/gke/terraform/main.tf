# GKE test cluster for the power-budget operator: a small CPU pool for everything except the
# model, and one node with a real NVIDIA T4 GPU.
#
#   terraform init && terraform apply -var project=<id>      (or: make gke-up)
#   terraform destroy -var project=<id>                      (or: make gke-down)  <- after EVERY session
#
# Terraform keeps a state file here (terraform.tfstate) recording what it created; it is
# git-ignored. Do not delete it while the cluster exists, or `destroy` cannot find the resources.

terraform {
  required_version = ">= 1.5"
  required_providers {
    google = { source = "hashicorp/google", version = "~> 6.0" }
  }
}

provider "google" {
  project = var.project
  region  = var.region
}

# APIs the project needs. disable_on_destroy=false: leave them on for other coursework.
resource "google_project_service" "apis" {
  for_each           = toset(["compute.googleapis.com", "container.googleapis.com", "artifactregistry.googleapis.com"])
  service            = each.key
  disable_on_destroy = false
}

# Private Docker registry for our own image (the nodes pull from here).
resource "google_artifact_registry_repository" "pbo" {
  location      = var.region
  repository_id = "pbo"
  format        = "DOCKER"
  depends_on    = [google_project_service.apis]
}

# The nodes run as the project's default Compute Engine service account; let it pull our image.
data "google_compute_default_service_account" "default" {
  depends_on = [google_project_service.apis]
}

resource "google_artifact_registry_repository_iam_member" "node_pull" {
  location   = google_artifact_registry_repository.pbo.location
  repository = google_artifact_registry_repository.pbo.name
  role       = "roles/artifactregistry.reader"
  member     = "serviceAccount:${data.google_compute_default_service_account.default.email}"
}

# Zonal cluster (one control plane; the first zonal cluster per billing account is free of the
# management fee). We remove the default node pool and define our own two below.
resource "google_container_cluster" "pbo" {
  name                     = "pbo"
  location                 = var.zone
  remove_default_node_pool = true
  initial_node_count       = 1
  deletion_protection      = false # allow `terraform destroy`
  depends_on               = [google_project_service.apis]
}

# CPU pool: Prometheus, load generator, gateway, operator, and (session 2) emulated GPU servers.
resource "google_container_node_pool" "cpu" {
  name       = "pbo-cpu"
  cluster    = google_container_cluster.pbo.name
  location   = var.zone
  node_count = var.cpu_nodes
  node_config {
    machine_type = "e2-standard-2" # 2 vCPU, 8 GB
    spot         = var.spot
    disk_size_gb = 50
    disk_type    = "pd-standard"
    labels       = { "pbo.dev/gpu" = "emulated" }
    oauth_scopes = ["https://www.googleapis.com/auth/cloud-platform"]
  }
}

# GPU pool: one n1-standard-4 with one T4. GKE installs the NVIDIA driver (gpu_driver_version)
# and taints the node so that only pods asking for a GPU (or tolerating the taint) land on it.
resource "google_container_node_pool" "gpu" {
  name       = "pbo-t4"
  cluster    = google_container_cluster.pbo.name
  location   = var.zone
  node_count = var.gpu_nodes
  node_config {
    machine_type = "n1-standard-4" # 4 vCPU, 15 GB; N1 is the family T4s attach to
    spot         = var.spot
    disk_size_gb = 100 # the vLLM image alone is ~10 GB
    # pd-balanced (SSD-backed), not pd-standard: on a standard disk, unpacking the vLLM image took
    # over 30 minutes, and every Spot reclaim repeats it.
    disk_type    = "pd-balanced"
    labels       = { "pbo.dev/gpu" = "real" }
    oauth_scopes = ["https://www.googleapis.com/auth/cloud-platform"]
    guest_accelerator {
      type  = "nvidia-tesla-t4"
      count = 1
      gpu_driver_installation_config {
        gpu_driver_version = "LATEST"
      }
    }
  }
}
