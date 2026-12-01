variable "project" {
  description = "GCP project id (must have T4 quota)"
  type        = string
}

variable "region" {
  type    = string
  default = "us-central1"
}

variable "zone" {
  description = "Zone for the cluster and both node pools. If T4s are unavailable, try another (us-central1-b, -c, -f)."
  type        = string
  default     = "us-central1-a"
}

variable "spot" {
  description = "Use Spot VMs (much cheaper, can be reclaimed). Set false if no Spot T4 is available."
  type        = bool
  default     = true
}

variable "cpu_nodes" {
  description = "CPU nodes: 2 for the T4 measurements, 5 for the mixed real + emulated event."
  type        = number
  default     = 2
}

variable "gpu_nodes" {
  type    = number
  default = 1
}
