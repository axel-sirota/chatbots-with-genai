# vpc.tf - the network for the MedAssist production stack (Module 8, video 5).
#
# The standard public/private split for an ALB-fronted Fargate service:
#   - the ALB lives in PUBLIC subnets (it needs an internet-facing address);
#   - the ECS tasks live in PRIVATE subnets (they are never directly reachable from the internet; the
#     ALB is the only way in);
#   - subnets are spread across >= 2 Availability Zones so the ALB and service are AZ-redundant;
#   - a NAT gateway gives the private tasks outbound internet (to call the LLM API, pull from ECR via
#     the NAT path, fetch the cost map, etc.) without being inbound-reachable.
#
# Security groups enforce the boundary:
#   - the ALB SG allows inbound on the listener port from the internet;
#   - the task SG allows inbound ONLY from the ALB SG on the container port (no other source can reach
#     the tasks), and all outbound.
#
# Validated against the AWS ECS/Fargate + ALB networking guidance (public ALB, private tasks, awsvpc
# IP targets), 2026-06-25.

data "aws_availability_zones" "available" {
  state = "available"
}

locals {
  azs            = slice(data.aws_availability_zones.available.names, 0, var.az_count)
  public_subnets = [for i in range(var.az_count) : cidrsubnet(var.vpc_cidr, 8, i)]
  # private subnets offset so they do not overlap the public ones
  private_subnets = [for i in range(var.az_count) : cidrsubnet(var.vpc_cidr, 8, i + 100)]
}

resource "aws_vpc" "main" {
  cidr_block           = var.vpc_cidr
  enable_dns_support   = true
  enable_dns_hostnames = true

  tags = { Name = "${var.project_name}-vpc" }
}

resource "aws_internet_gateway" "main" {
  vpc_id = aws_vpc.main.id
  tags   = { Name = "${var.project_name}-igw" }
}

resource "aws_subnet" "public" {
  count                   = var.az_count
  vpc_id                  = aws_vpc.main.id
  cidr_block              = local.public_subnets[count.index]
  availability_zone       = local.azs[count.index]
  map_public_ip_on_launch = true

  tags = { Name = "${var.project_name}-public-${local.azs[count.index]}" }
}

resource "aws_subnet" "private" {
  count             = var.az_count
  vpc_id            = aws_vpc.main.id
  cidr_block        = local.private_subnets[count.index]
  availability_zone = local.azs[count.index]

  tags = { Name = "${var.project_name}-private-${local.azs[count.index]}" }
}

# Public route table: default route to the internet gateway.
resource "aws_route_table" "public" {
  vpc_id = aws_vpc.main.id

  route {
    cidr_block = "0.0.0.0/0"
    gateway_id = aws_internet_gateway.main.id
  }

  tags = { Name = "${var.project_name}-public-rt" }
}

resource "aws_route_table_association" "public" {
  count          = var.az_count
  subnet_id      = aws_subnet.public[count.index].id
  route_table_id = aws_route_table.public.id
}

# One NAT gateway (in the first public subnet) for private-subnet outbound internet.
resource "aws_eip" "nat" {
  domain = "vpc"
  tags   = { Name = "${var.project_name}-nat-eip" }
}

resource "aws_nat_gateway" "main" {
  allocation_id = aws_eip.nat.id
  subnet_id     = aws_subnet.public[0].id
  tags          = { Name = "${var.project_name}-nat" }

  depends_on = [aws_internet_gateway.main]
}

resource "aws_route_table" "private" {
  vpc_id = aws_vpc.main.id

  route {
    cidr_block     = "0.0.0.0/0"
    nat_gateway_id = aws_nat_gateway.main.id
  }

  tags = { Name = "${var.project_name}-private-rt" }
}

resource "aws_route_table_association" "private" {
  count          = var.az_count
  subnet_id      = aws_subnet.private[count.index].id
  route_table_id = aws_route_table.private.id
}

# The ALB security group: inbound HTTP from the internet, all outbound.
resource "aws_security_group" "alb" {
  name        = "${var.project_name}-alb-sg"
  description = "Allow inbound HTTP to the MedAssist ALB"
  vpc_id      = aws_vpc.main.id

  ingress {
    description = "HTTP from anywhere to the ALB listener"
    from_port   = 80
    to_port     = 80
    protocol    = "tcp"
    cidr_blocks = ["0.0.0.0/0"]
  }

  egress {
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }

  tags = { Name = "${var.project_name}-alb-sg" }
}

# The task security group: inbound ONLY from the ALB SG on the container port; all outbound.
resource "aws_security_group" "task" {
  name        = "${var.project_name}-task-sg"
  description = "Allow inbound to the MedAssist tasks only from the ALB"
  vpc_id      = aws_vpc.main.id

  ingress {
    description     = "Container port, only from the ALB security group"
    from_port       = var.container_port
    to_port         = var.container_port
    protocol        = "tcp"
    security_groups = [aws_security_group.alb.id]
  }

  egress {
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }

  tags = { Name = "${var.project_name}-task-sg" }
}
