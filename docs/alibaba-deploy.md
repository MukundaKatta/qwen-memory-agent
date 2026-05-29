# Running on Qwen Cloud + Alibaba Cloud

Two hackathon requirements covered here: the agent must call **Qwen models on
Qwen Cloud**, and the backend must **run on Alibaba Cloud** with a short
proof-of-deployment recording.

## 1. Qwen model access (Qwen Cloud / DashScope)

1. Create an Alibaba Cloud account and enable **Model Studio (DashScope)**.
2. Create an API key and export it:

   ```bash
   export DASHSCOPE_API_KEY="sk-..."
   ```

3. `QwenClient` targets the DashScope OpenAI-compatible endpoint
   (`https://dashscope-intl.aliyuncs.com/compatible-mode/v1`), default `qwen-plus`.
   Use `qwen-max` for harder reasoning via `QwenClient(model="qwen-max")`.

```bash
pip install -r requirements-server.txt
```

## 2. Deploy the backend on Alibaba Cloud

This repo ships a `Dockerfile`, `requirements-server.txt`, and a
`deploy/alibaba.sh` helper. The experience memory persists to `/data`, so attach
a volume there to keep memory across restarts.

```bash
./deploy/alibaba.sh build                            # build the backend image
DASHSCOPE_API_KEY=sk-... ./deploy/alibaba.sh run     # run locally on :8080 (mounts ./data)

# push to Alibaba Cloud Container Registry, then create an FC/SAE app from it:
ACR_REGISTRY=registry.cn-hangzhou.aliyuncs.com ACR_NAMESPACE=<ns> ACR_USERNAME=<user> \
  ./deploy/alibaba.sh push
```

Targets that satisfy "backend runs on Alibaba Cloud":

- **Function Compute (container)** — set `DASHSCOPE_API_KEY` + `MEMORY_PATH`, mount NAS at `/data`.
- **Serverless App Engine (SAE)** / **ACK** — deploy the image, attach a persistent volume at `/data`.
- **ECS** — simplest to screen-record; run the container with `-v /data:/data`.

Endpoints: `GET /healthz`, `POST /handle {task, tags, k}`, `GET /memory/stats`,
`POST /memory/consolidate`. The shared memory means repeated calls accumulate
experience you can watch grow via `/memory/stats`.

## 3. Proof-of-deployment recording (required)

Record a short clip showing the Alibaba Cloud console (the FC/SAE/ECS resource
deployed and healthy), then a `curl` to `/handle` returning an answer plus growing
`/memory/stats`. Upload it alongside the ~3-minute demo video.

## 4. Submission checklist (Qwen Cloud hackathon)

- [x] Public code repo with open-source license — this repo (MIT).
- [x] Architecture diagram — `docs/architecture.md`.
- [x] Text description of features — `README.md`.
- [ ] Uses Qwen models on Qwen Cloud — set `DASHSCOPE_API_KEY`, run `QwenClient`.
- [ ] Proof of Alibaba Cloud deployment recording — section 3 (you record it).
- [ ] ~3-minute demo video on YouTube/Vimeo/Facebook — (you record it).
- [ ] Track: **MemoryAgent**.
