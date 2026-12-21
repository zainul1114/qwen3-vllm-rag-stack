# Azile Unified MLOps Platform — Overall Architecture & Deployment Guide

This master guide provides an end-to-end overview of the **Azile Unified MLOps Platform** deployed on **`blraihub`** (`Rocky Linux 8.10`, `RTX A4000`, `http://10.75.22.61:8741`, Docker bridge network `vllm-net`), and indexes the six phase-wise deployment documents.

---

## 1. Platform Overview

```mermaid
flowchart TB
    P1["Phase 1: Access, Portal & Identity\n(Nginx :8741, Keycloak SSO, oauth2-proxy, Portal UI)"]
    P2["Phase 2: vLLM & vLLM-Router\n(RTX A4000 GPU Inference, Routing, Embeddings)"]
    P3["Phase 3: Dev & MLOps CI/CD\n(JupyterHub, Gitea, azile-ci-runner:ml-v1)"]
    P4["Phase 4: Registry, LLM Gateway & Serving\n(MLflow @champion, LiteLLM, azile-xgb-api, azile-anomaly-api)"]
    P5["Phase 5: Observability & Storage\n(Pushgateway, Prometheus, Alerts, cAdvisor, PostgreSQL, Bind Mounts)"]
    P6["Phase 6: Unified Visualization\n(Grafana Dashboards — Root & Provisioned Folders)"]

    P1 --> P3
    P1 --> P4
    P1 --> P6
    P3 --> P4
    P4 --> P2
    P3 --> P5
    P4 --> P5
    P2 --> P5
    P5 --> P6
```

---

## 2. Phase-Wise Document Index

| Phase | Document | Scope |
| --- | --- | --- |
| **Phase 1** | `01_access_portal_identity.md` | Portal UI (`portal/index.html`), `azile-nginx` reverse proxy, Keycloak SSO (`realm: azile`), `oauth2-proxy`, and route hardening |
| **Phase 2** | `02_vllm_and_router_workflow.md` | vLLM inference engine on RTX A4000, `vllm-router` request routing, and integration with LiteLLM, CI/CD, and Anomaly/RAG workflows |
| **Phase 3** | `03_dev_mlops_cicd.md` | JupyterHub (`alice`), Gitea (`azile-mlops/azile-platform`), pre-baked `azile-ci-runner:ml-v1`, repo secrets, and `ml-cicd.yml` |
| **Phase 4** | `04_model_registry_llm_serving.md` | MLflow Tracking & Registry (`@champion` promotion), LiteLLM Proxy (`qwen3-1.7b`), `azile-xgb-api`, `azile-anomaly-api`, and standalone immutable builds |
| **Phase 5** | `05_observability_storage.md` | Pushgateway, Prometheus scraping, `alerts.yml` (11 rules), cAdvisor/DCGM, PostgreSQL (`azile-postgres`), and host bind-mount management |
| **Phase 6** | `06_unified_visualization_grafana.md` | Grafana provisioning (`PBFA97CFB590B2093`), root-level `azile-xgb-serving` (17 panels), `azile-xgboost-e2e`, `azile-anomaly-detection`, and `azile-sklearn-e2e` |

---

## 3. Core Service Inventory

| Service | Container | Internal `vllm-net` URL | External Portal Path |
| --- | --- | --- | --- |
| **Portal & Reverse Proxy** | `azile-nginx` | `http://azile-nginx` | `/` |
| **Identity & SSO** | `azile-keycloak` / `azile-oauth2-proxy` | `http://azile-oauth2-proxy:4180` | `/auth/admin/` |
| **Gitea & Actions** | `azile-gitea` / `azile-gitea-runner` | `http://azile-gitea:3000` | `/gitea/` |
| **JupyterHub** | `azile-jupyterhub` | *(internal)* | `/jupyter/` |
| **MLflow** | `azile-mlflow` | `http://azile-mlflow:5000/mlflow` | `/mlflow/` |
| **LiteLLM Proxy** | `azile-litellm` | `http://azile-litellm:4000/v1` | `/litellm/ui/` |
| **XGBoost Serving API** | `azile-xgb-api` | `http://azile-xgb-api:8000` | `/xgb-api/docs` |
| **Anomaly Scoring API** | `azile-anomaly-api` | `http://azile-anomaly-api:8090` | `/anomaly/docs` |
| **Pushgateway** | `azile-pushgateway` | `http://azile-pushgateway:9091` | *(internal)* |
| **Prometheus** | `azile-prometheus` | `http://azile-prometheus:9090` | `/prometheus/` |
| **cAdvisor** | `azile-cadvisor` | *(internal)* | `/cadvisor/` |
| **Grafana** | `azile-grafana` | *(internal)* | `/grafana/` |
| **PostgreSQL** | `azile-postgres` | `azile-postgres:5432` | *(internal)* |

---

## 4. End-to-End Execution Order

1. **Bootstrap network & storage (Phase 5):** Create `vllm-net`, start `azile-postgres`, verify host bind mounts under `/share/home/genuser/vllm`.
2. **Stand up Identity & Edge Proxy (Phase 1):** Start Keycloak (`realm: azile`), `azile-oauth2-proxy`, and `azile-nginx` with `portal/index.html`.
3. **Start LLM Inference & Routing (Phase 2):** Launch vLLM & `vllm-router` on RTX A4000 and verify health endpoints.
4. **Deploy Registry, Gateway & Serving (Phase 4):** Launch `azile-mlflow`, `azile-litellm`, `azile-anomaly-api`, and `azile-xgb-api`.
5. **Enable Dev & MLOps CI/CD (Phase 3):** Build `azile-ci-runner:ml-v1`, register org-scoped runner (`owner_id = 2`), configure repo secret `LITELLM_CI_KEY`, and push `.gitea/workflows/ml-cicd.yml`.
6. **Activate Observability & Dashboards (Phases 5 & 6):** Configure `monitoring/prometheus.yml`, `alerts.yml`, and Grafana dashboard providers (`dashboards-root/` for top-level serving dashboards).