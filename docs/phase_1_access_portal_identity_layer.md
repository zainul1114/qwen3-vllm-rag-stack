# Phase 1: Access, Portal & Identity Layer

This phase establishes a single secure entry point (`http://192.168.232.50:8741`) for all Azile MLOps services using **Nginx (`azile-nginx`)**, **Keycloak (`realm: azile`)**, **OAuth2-Proxy (`azile-oauth2-proxy`)**, and the **Azile Unified Portal (`portal/index.html`)**.

---

## 1. Architecture

```mermaid
flowchart LR
    USER["Browser / API Client"] --> NGX["azile-nginx (:8741)"]
    NGX -->|"auth_request /oauth2/auth"| OAUTH["azile-oauth2-proxy"]
    OAUTH -->|"OIDC Token / Session"| KC["Keycloak (realm: azile)"]
    NGX -->|"/"| PORTAL["Portal UI (/usr/share/nginx/html)"]
    NGX -->|"/gitea/, /mlflow/, /jupyter/"| DEV["Dev & Registry Services"]
    NGX -->|"/xgb-api/, /anomaly/, /litellm/ui/"| API["Serving & Gateway Services"]
    NGX -->|"/grafana/, /prometheus/, /cadvisor/"| OBS["Observability Services"]
    NGX -->|"/xgb-api/metrics -> 403"| DENY["Blocked Externally"]
```

### Key Responsibilities
- **Single Sign-On (SSO):** Keycloak manages `azile-admin` and `azile-viewer` roles; `azile-oauth2-proxy` validates sessions via Nginx `auth_request /oauth2/auth` and redirects unauthenticated requests (`HTTP 302`) to `/oauth2/start?rd=<path>`.
- **Portal UI (`portal/index.html`):** Directory-mounted into `azile-nginx` (`/usr/share/nginx/html`). Renders tool cards with category filters (`All Tools`, `ML & LLM`, `Observability`, `API & Identity`), live `data-probe` health badges (`● Online`), and copyable internal `vllm-net` endpoints.
- **Route Hardening:** Prometheus `/metrics` endpoints (e.g., `/xgb-api/metrics`) return `403 Forbidden` externally while remaining scrapable inside `vllm-net`.

---

## 2. Deployment Steps

### Step 1: Verify Volume Mounts in `docker-compose.yml`
Ensure `azile-nginx` mounts the host config and portal directory:
```yaml
  nginx:
    image: nginx:alpine
    container_name: azile-nginx
    ports:
      - "8741:80"
    volumes:
      - ./nginx/nginx.conf:/etc/nginx/nginx.conf:ro
      - ./portal:/usr/share/nginx/html:ro
    networks:
      - vllm-net
```

### Step 2: Configure Protected Service Routes in `nginx/nginx.conf`
Follow the standard SSO proxy pattern used for `/anomaly/` and `/xgb-api/`:
```nginx
        location = /xgb-api { return 302 /xgb-api/docs; }

        location = /xgb-api/metrics {
            deny all;
        }

        location /xgb-api/ {
            auth_request /oauth2/auth;
            error_page 401 = @oauth2_signin;

            proxy_pass http://azile-xgb-api:8000/;
            proxy_http_version 1.1;
            proxy_set_header Host               $http_host;
            proxy_set_header X-Real-IP          $remote_addr;
            proxy_set_header X-Forwarded-For    $proxy_add_x_forwarded_for;
            proxy_set_header X-Forwarded-Proto  $scheme;
            proxy_set_header X-Forwarded-Host   $http_host;
            proxy_set_header X-Forwarded-Port   8741;
            proxy_set_header X-Forwarded-Prefix /xgb-api;
            proxy_read_timeout 120s;
        }
```

### Step 3: Apply Changes & Handle Single-File Bind Mounts
> **Operational Note:** Because `nginx/nginx.conf` is a single-file bind mount, editing it with `vim` replaces the host inode. Always run `docker restart azile-nginx` (rather than only `nginx -s reload`) so the container mounts the updated inode.

```bash
cd /share/home/genuser/vllm
docker restart azile-nginx
docker exec azile-nginx nginx -t
```

### Step 4: Add Tool Cards to `portal/index.html`
Because `./portal` is directory-mounted, edits to `portal/index.html` take effect immediately on browser refresh (`Ctrl+Shift+R`). Each card uses `data-cat` for tab filtering and `data-probe` for the live status badge (e.g., `data-probe="/xgb-api/ready"`).

---

## 3. Verification

```bash
for p in /xgb-api/health /xgb-api/ready /xgb-api/docs /xgb-api/metrics /anomaly/health; do
  printf "%-18s -> " "$p"
  curl -sSI "http://10.75.22.61:8741${p}" | grep -iE '^(HTTP/|location:)' | tr '\r\n' ' '
  echo
done
```
- **Expected:** Protected routes return `HTTP/1.1 302` → `Location: /oauth2/start?rd=...`; `/xgb-api/metrics` returns `HTTP/1.1 403 Forbidden`.
- **Browser:** Open `http://10.75.22.61:8741/`, sign in via Keycloak, and confirm all cards flip from `Checking` to **`● Online`**.
