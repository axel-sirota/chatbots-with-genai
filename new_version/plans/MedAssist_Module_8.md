# MedAssist Course

## Module 8: Deploy to Production with Terraform and AWS ECS

Goal of the module: deploy MedAssist the way a regulated product actually ships, as a container on AWS ECS with the whole stack defined in Terraform and a real monitoring setup. We containerize the app, push it to a registry, build the infrastructure step by step in Terraform, wire secrets and least privilege access, go live behind a load balancer, then stand up Grafana and a monitoring stack. We close with the production MedAssist scored and observed.

---

### Video 1 - Slide: Production on AWS, the Moving Parts

**Topic to introduce:** Shipping for real means more than running a script: you need a container registry, a place to run the container, a network, a load balancer, secrets, and least privilege access, all reproducible. This slide maps the pieces, ECR, ECS on Fargate, a VPC, an ALB, IAM, and Secrets Manager, and explains why we define them as code with Terraform rather than clicking through the console.

---

### Video 2: Containerize MedAssist with Docker

**Description:** We write a Dockerfile that packages the app and its dependencies and run the container locally to confirm it behaves exactly like the laptop version. This is the isolated step, the image proven before any cloud is involved.

**Explained with:** a markdown view of the Dockerfile, plus a Mermaid diagram of the build and a screenshot of the container running locally.

**Before:** an app that runs only in your local environment.

**After:** a container image that runs MedAssist anywhere Docker runs.

**Learning objective towards:** containerize the app and verify the image locally.

---

### Video 3: Push the Image to Amazon ECR

**Description:** We create an ECR repository and push the image with a small build and push script, so AWS has a versioned image to run. This is the bridge from a local container to something the cloud can pull.

**Explained with:** a Mermaid diagram of the build, tag, and push flow into ECR, plus screenshots of the pushed image and its tag.

**Before:** an image that exists only on your machine.

**After:** a versioned image stored in ECR ready for ECS to pull.

**Learning objective towards:** publish the container image to ECR.

---

### Video 4: Terraform Basics for This Stack

**Description:** We set up the Terraform project, the provider, remote state, and variables, and explain the plan and apply cycle so changes are reviewable and repeatable. This grounds the infrastructure as code before we define any resources.

**Explained with:** a Mermaid diagram of the Terraform workflow from code to plan to apply, plus a markdown view of the provider and variables files.

**Before:** infrastructure that would be created by hand and hard to reproduce.

**After:** a Terraform project ready to define the stack as code.

**Learning objective towards:** structure a Terraform project with provider, state, and variables.

---

### Video 5: Define the Network and the ECS Cluster

**Description:** In Terraform we define the VPC, subnets, and security groups, then the ECS cluster that will run the service on Fargate. We explain each resource as we add it so the network is understood, not copied.

**Explained with:** a Mermaid diagram of the VPC, subnets, security groups, and cluster, plus the matching Terraform resource blocks.

**Before:** no network or compute defined for the app.

**After:** a VPC and an ECS cluster defined in Terraform.

**Learning objective towards:** define the network and an ECS cluster as Terraform resources.

---

### Video 6: Define the Service, Task, and Load Balancer

**Description:** We write the ECS task definition that runs our ECR image with its environment, the ECS service that keeps it running, and an Application Load Balancer with a health check in front of it. This is the core of getting the container served to the internet.

**Explained with:** a Mermaid diagram of the ALB to service to task path, plus the Terraform blocks for the task definition, service, and load balancer.

**Before:** a cluster with nothing running on it.

**After:** a task, service, and load balancer defined to serve the container.

**Learning objective towards:** define the ECS task, service, and ALB in Terraform.

---

### Video 7: Wire Secrets and Least Privilege IAM

**Description:** We move API keys and AWS access into Secrets Manager and give the task an IAM role scoped to only what it needs, the specific Bedrock, S3, and Knowledge Base actions and nothing more. Secrets stay out of the image and permissions stay tight.

**Explained with:** a Mermaid diagram of the task role and which services it may reach, plus the Terraform for the secrets and the scoped policy.

**Before:** keys in the image and broad permissions.

**After:** secrets in Secrets Manager and a least privilege task role.

**Learning objective towards:** wire secrets and a least privilege IAM role for the task.

---

### Video 8: terraform apply and Go Live

**Description:** We run plan to review the changes, apply to create the stack, and hit the load balancer URL to see the production MedAssist respond. The whole environment comes up from code in one command.

**Explained with:** screenshots of the plan output and the live app at the load balancer URL, plus a Mermaid diagram of the running stack.

**Before:** infrastructure defined but not yet created.

**After:** MedAssist live in production behind a load balancer.

**Learning objective towards:** apply the Terraform stack and reach the running service.

---

### Video 9: Monitoring with Grafana and the Stack

**Description:** A production service needs eyes on it, so we collect metrics and logs, stand up Grafana with dashboards for latency, error rate, and cost, and connect the request traces from earlier so one place shows health and behavior. We add a couple of alerts for the failure modes that matter.

**Explained with:** screenshots of a Grafana dashboard for MedAssist, plus a Mermaid diagram of metrics and logs flowing into Grafana and alerts.

**Before:** a running service with no view of its health.

**After:** Grafana dashboards and alerts watching latency, errors, and cost.

**Learning objective towards:** stand up Grafana dashboards and alerts for the service.

---

### Video 10: Update, Roll Back, and Tear Down

**Description:** We ship a new image version through the stack, practice rolling back when a deploy goes wrong, and run a clean teardown so an experiment does not keep billing. These are the everyday operations that keep a production service safe and affordable.

**Explained with:** a Mermaid diagram of the deploy and rollback flow, plus screenshots of a version swap and a destroy.

**Before:** a stack you can create but not safely change or remove.

**After:** a stack you can update, roll back, and tear down on demand.

**Learning objective towards:** update, roll back, and destroy the stack safely.

---

### Video 11: The Production MedAssist, Scored and Observed

**Description:** We run the full probe set against the production URL and watch it land on the Grafana dashboard in real time, so correctness and operability are shown together. This is the finished, deployed, monitored MedAssist.

**Explained with:** a markdown scoreboard of the probes against production, plus screenshots of the requests appearing live in Grafana.

**Before:** a production service validated only by a single visit.

**After:** a production MedAssist proven on the probe set and visible in monitoring.

**Learning objective towards:** validate the production deployment while observing it in monitoring.

---

## Module 8 Epilogue: The HIPAA-Ready MedAssist

Goal of the epilogue: bring every piece into the configuration a regulated medical deployment would actually run, fully inside AWS, with the model on Bedrock, retrieval on a Knowledge Base, the classifier on SageMaker, and an audit and encryption story that supports HIPAA. This is the course capstone.

### Video E1 - Slide: Everything Inside the Account

**Topic to introduce:** The production stack already runs the app on ECS, and the per module epilogues moved the model, retrieval, and specialists into AWS. This slide assembles the full picture, a MedAssist where nothing leaves the account, and names what HIPAA additionally asks for: a business associate agreement, encryption, access control, and an audit trail.

### Video E2: Run Model, Retrieval, and Specialists All In-Account

**Description:** We point the production app at Claude on Bedrock, the Bedrock Knowledge Base, and the SageMaker hosted classifier, so every model and data call happens inside the account. Combined with the ECS deployment, the entire system is now in-account.

**Explained with:** a Mermaid diagram of the full stack inside the AWS boundary, app, model, retrieval, and specialists, plus a before and after of the endpoints.

**Before:** a production app that still reached external model or retrieval services.

**After:** a production app whose model, retrieval, and specialists all run in-account.

**Learning objective towards:** run the full MedAssist with all model and data services inside AWS.

### Video E3: Audit, Encryption, and Access Control End to End

**Description:** We close the compliance story, encryption at rest and in transit, least privilege access, an audit trail from the Langfuse traces and AWS logging, and the business associate agreement that underpins handling protected health information. The learner leaves with a deployment that is defensible, not just functional.

**Explained with:** a Mermaid diagram of the encryption, access, and audit controls across the stack, plus a markdown checklist of the HIPAA relevant pieces.

**Before:** an in-account system without an explicit compliance story.

**After:** an in-account system with encryption, access control, and an audit trail in place.

**Learning objective towards:** put encryption, access control, and auditing in place for a HIPAA aligned deployment.
