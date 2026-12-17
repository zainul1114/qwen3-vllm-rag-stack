# Azile Chat — Observability & Monitoring Stack

Full-stack monitoring for the 3-model vLLM + Qdrant RAG deployment on a single **NVIDIA RTX A4000** GPU.

## Services & Ports

| Service | Container | Host Port | Purpose |
|---|---|---:|---|
| **Prometheus** | `azile-prometheus` | `9091` | Scrapes vLLM, Qdrant, DCGM Exporter, and cAdvisor every 15s |
| **Grafana** | `azile-grafana` | `3000` | Auto-provisioned dashboards and alerting |
| **NVIDIA DCGM Exporter** | `azile-dcgm-exporter` | `9404` | Hardware GPU telemetry (utilization, VRAM, temp, power, clocks, PCIe, row remaps) |
| **cAdvisor** | `azile-cadvisor` | `8088` | Per-container CPU, RAM, network, and filesystem I/O metrics |

## Auto-Provisioned Grafana Dashboards

Located in `monitoring/grafana/provisioning/dashboards/`:

1. **`azile_rag_dashboard.json`** — *Azile Chat — 3-Model vLLM & Qdrant RAG*: Running/waiting requests, prompt & generation tok/s, TTFT (p50/p95), E2E latency, KV cache usage, Qdrant vector counts/REST rates, and a summary GPU Hardware row.
2. **`azile_gpu_dcgm_dashboard.json`** — *Azile GPU — NVIDIA RTX A4000 (DCGM Full Metrics)*: All 23 unit-suffixed DCGM metrics (`_RATIO`, `_BYTES`, `_CELSIUS`, `_WATTS`, `_HERTZ`) across Compute/Tensor profiling, VRAM breakdown, thermals/power/clocks, and PCIe/row-remap health.
3. **`azile_docker_stack_dashboard.json`** — *Azile vLLM — Docker Compose Stack*: Per-container CPU cores, memory working set, network Rx/Tx, and disk I/O with a `$container` filter dropdown.

## Alerting Rules (`monitoring/alerts.yml`)

* **`azile_rag_alerts`**: vLLM downtime, high/critical KV cache usage (`>85%` / `>95%`), and queue saturation.
* **`azile_gpu_alerts`**:
  * `GPUHighTemperature` (`>78°C` for 2m)
  * `GPUCriticalTemperature` (`>85°C` for 1m)
  * `GPUHighVRAMUsage` (`>95%` for 2m)
  * `GPURowRemapFailed` (`>0` for 1m)

## Useful Commands

```bash
# Validate Prometheus config and alert rules
docker exec azile-prometheus promtool check config /etc/prometheus/prometheus.yml
docker exec azile-prometheus promtool check rules /etc/prometheus/alerts.yml

# Restart monitoring services
docker compose up -d prometheus grafana dcgm-exporter cadvisor

```
## vLLM & Qdrant RAG
![vLLM Qdrant RAG](../images/vllm_qdrant_rag.png)

## Docker Compose Stack
![Docker Compose Stack](../images/vllm_compose_stack.png)

## NVIDIA RTX A4000 (DCGM Full Metrics)
![DCGM Metrics](../images/DCGM_Metrics.png)
