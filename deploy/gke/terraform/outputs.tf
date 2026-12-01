output "image_repo" {
  description = "Push the pbo image here"
  value       = "${var.region}-docker.pkg.dev/${var.project}/pbo/pbo"
}

output "get_credentials" {
  value = "gcloud container clusters get-credentials pbo --zone ${var.zone} --project ${var.project}"
}
