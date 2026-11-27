# LTX 2.3 GGUF 16 GB — Worker local (API HTTP + Webhook)

Imagem Docker para rodar **em máquina local (GPU 16 GB)** o workflow LTX 2.3
IA2V Personal LoRA na variante **GGUF Q4_K_M** de `../ltx-2.3-16gb/`, com uma
**API HTTP assíncrona** e **feedback por webhook**.

- **Esqueleto** (handler, validação, ciclo de vida do ComfyUI, upload MinIO):
  `../ltx-2.3-serverless/` (worker Runpod).
- **Contrato de API/webhook**: `../ltx-2.3-serverless-vast/` (`POST /submit`,
  `POST /status`, eventos `job.started`/`job.completed`/`job.failed`,
  assinatura HMAC, espelho de status no MinIO).
- **Modelos e workflow**: `ltx-2.3-16gb/` (GGUF ~26 GiB baixados no boot para
  `$MODELS_ROOT`, nunca assados na imagem).

Nenhum dos paths de origem é alterado.

## Diferenças contratuais vs worker Vast (`ltx-2.3-serverless-vast`)

| Campo | Vast | Esta variante |
|---|---|---|
| `prompt` | obrigatório | **opcional** — sem prompt, usa o `DEFAULT_PROMPT` (token `glauberavatar`, trava de objetos, câmera estática) |
| `lora_strength` | 1.0 (máx 2) | **0.7** (máx 1) — default do worker Runpod |
| `image_strength` | 0.7 | **1.0** — default do worker Runpod |
| `duration_seconds` | mín 1 | **mín 5** (piso de lipsync) |
| `enable_prompt_enhance` | — | novo, **default `false`** (job pode enviar `true`) |
| `decode_tile_size` / `temporal_size` / `temporal_overlap` | — | novos, defaults **512 / 48 / 16** (perfil validado em 16 GB) |

Tudo o mais (envelope do webhook, `status_url`, HMAC, allowlist, retries,
`status.json` no MinIO) é idêntico ao contrato Vast.

## Como rodar

```bash
docker run -d --gpus all -p 8000:8000 \
  -v /dados/models:/data \
  -e MINIO_ENDPOINT=https://minio.example.com \
  -e MINIO_BUCKET=ltx-serverless \
  -e MINIO_ACCESS_KEY=... -e MINIO_SECRET_KEY=... \
  -e MINIO_ALLOWED_HOST=minio.example.com \
  -e API_TOKEN=troque-isto -e WEBHOOK_SECRET=troque-isto \
  ghcr.io/glauber-fullstackdev/ambienteavatar-ltx23-16gb-serverless:latest
```

No primeiro boot o worker baixa os ~26 GiB de modelos para `$MODELS_ROOT`
(volume montado) antes de expor jobs — acompanhe por `GET /health`
(`startup_done` / `comfyui`).

## API

### Face Fix V2 opcional

Para solicitar a etapa adicional, acrescente `"face_fix": {"enabled": true}`
ao corpo de `/submit` ou ao objeto `input` das rotas RunPod. Omitir o campo,
enviar `null` ou `{"enabled": false}` preserva o fluxo anterior. Exemplo:

```json
{
  "input": {
    "image_url": "https://minio.example.com/input/avatar.png",
    "audio_url": "https://minio.example.com/input/fala.wav",
    "face_fix": {"enabled": true}
  }
}
```

O exemplo usa o envelope de `POST /{endpointId}/run`; em `/submit`, envie os
campos diretamente e informe `project_id`. A resposta, o webhook e o status
mantêm os campos anteriores. `comfy_prompt_id` continua identificando a geração
original; as URLs apontam para o vídeo final e seu último frame.

O V2 usa o workflow e a identidade `glauberavatar` aprovados, com o modelo Q4.
Ele é ignorado quando a identidade, a LoRA ativa ou o modelo não correspondem.
O vídeo deve conter áudio. Se não houver rosto, a correção falhar, o áudio não
puder ser remultiplexado ou as verificações de duração, frames, FPS e dimensões
falharem, o resultado original é publicado. O motivo fica no log do worker
(`face_fix`); não há indicação adicional na resposta. A correção pode aumentar
tempo e uso de memória significativamente. Durações e qualidade visual ainda
precisam ser validadas em GPU antes do uso em produção; não há garantia de
suporte para todos os comprimentos.

O timeout do ComfyUI usa `COMFY_TIMEOUT_SECONDS` por etapa; operações locais de
mídia usam `FACE_FIX_MEDIA_TIMEOUT_SECONDS` (padrão 600). A imagem inclui o
workflow V2 e o VRGDG fixado; nenhuma instalação manual é necessária no boot.

**Licença:** os nodes opcionais do VRGDG têm uma licença própria, distinta da
Apache 2.0 do repositório principal. Ela permite produção interna de conteúdo,
mas prevê licença comercial separada para determinadas ofertas monetizadas de
software ou acesso hospedado. Confira `optional_nodes/LICENSE` no commit
`b00d2f64268a9aba6ec39d1fc4efce302df3b3c8` e os avisos dos assets de terceiros
antes de distribuir ou oferecer o serviço.

O workflow de publicação serverless é manual e publica apenas uma tag de SHA;
ele não atualiza `latest` nem `v1.0`. Antes de um deploy, confirme o digest da
imagem efetivamente em uso e mantenha-o disponível para rollback. O ID local
registrado na especificação não é um digest de registry. A aprovação do deploy
e os testes de imagem/GPU são necessários antes de trocar a imagem em produção.

### `POST /submit` → 202

```json
{
  "project_id": "meu-projeto",
  "job_id": "opcional (uuid hex por default)",
  "image_url": "https://minio.example.com/input/avatar.png?...",
  "audio_url": "https://minio.example.com/input/fala.wav?...",
  "prompt": "opcional; ausente -> DEFAULT_PROMPT",
  "negative_prompt": "opcional (o negative do template 2.3 é fixo)",
  "webhook": { "url": "https://backend/hook", "extra_params": {"origin": "app"} },
  "width": 704, "height": 1280,          // %32
  "duration_seconds": 18.0,              // 5–30
  "fps": 24,                             // 8–30
  "audio_start_seconds": 0.0,            // 0–3600
  "seed": 0,                             // omitido = aleatório
  "lora_strength": 0.7,                  // 0–1
  "image_strength": 1.0,                 // 0–1
  "enable_prompt_enhance": false,        // default false; true liga o Gemma enhancer
  "decode_tile_size": 512,               // 256–1024
  "temporal_size": 48,                   // 16–4096
  "temporal_overlap": 16,                // 4+ e < temporal_size
  "base_sigmas": null, "refine_sigmas": null
}
```

Erros: `422` validação, `409` worker ocupado, `401` token inválido.

### `POST /status` (`{"job_id": "..."}`) e `GET /health`

Ambas incluem, para jobs em fila/execução, o campo **aditivo** `"progress"`:

```json
{ "phase": "queueing", "percent": 3.0, "step": null, "total_steps": null }
```

Fases: `downloading` (0–3%) → `queueing` (3–5%) → `sampling` (5–80%) →
`decoding` (VAEDecodeTiled, 80–97%) → `uploading` (97–99%) → `done` (100%).
O percentual vem dos eventos de progresso do ComfyUI via WebSocket; se o
WebSocket falhar, o painel cai para o percentual por fase (checkpoints).
Jobs aguardando na fila (rotas RunPod) aparecem com fase `queued` (0%) e
ganham também o campo **aditivo** `"queue_position"` (1-based) em
`GET /{endpointId}/status/{jobId}`.

## Painel (`GET /dashboard`)

Página servida pelo próprio worker para acompanhar a fila:

- **Job atual**: fase em PT-BR, barra de % grande, passo do sampler, tempo
  decorrido e estimativa de término (ETA extrapolada do % atual)
- **Lista única de jobs** (do mais recente para o mais antigo) com badge por
  item: **▶ em progresso** (% ao vivo + fase), **⏳ enfileirado** (posição na
  fila + botão cancelar), **✓ gerado** (tempo de geração + link do vídeo),
  **🚫 cancelado**, **✗ falhou** (com o erro)
- **Contadores**: `X na fila · Y em progresso · Z gerados · N cancelados ·
  M falharam`
- **Worker**: badges de bootstrap/ComfyUI/ocupado

Polling a cada 1,5s (compatível com túnel Cloudflare). Com `API_TOKEN`
definido, `/dashboard/api/summary` exige o token via `?token=` (o painel pede
uma vez e guarda no navegador) ou `Authorization: Bearer`. A página em si é
estática e não expõe dados. O botão **cancelar** nos itens enfileirados chama
a rota RunPod `POST /{endpointId}/cancel/{jobId}` com o mesmo token.

## Camada de compatibilidade RunPod (backend `runpod-render.service`)

O backend de produção foi construído contra o proxy do RunPod serverless. As
rotas abaixo falam **esse protocolo** em paralelo ao contrato vast — nenhuma
das duas é afetada pela outra. Qualquer valor no segmento `{endpointId}` é
aceito (o worker não valida o id do endpoint).

| Backend RunPod | Rota aqui | Observação |
|---|---|---|
| `POST /{endpointId}/run` body `{"input": {...}, "webhook": "https://..."}` | idem | responde `200 {"id": "<jobId>", "status": "IN_QUEUE"}`; com a GPU ocupada o job **entra na fila** (FIFO) |
| `POST /{endpointId}/runsync` | idem | espera até `RUNSYNC_WAIT_SECONDS` (default 85s) e responde o status; depois disso `IN_PROGRESS`/`IN_QUEUE` |
| `GET /{endpointId}/status/{jobId}` | idem | `{"id", "status": IN_QUEUE\|IN_PROGRESS\|COMPLETED\|FAILED, "output": ..., "error": ...}`; 404 se desconhecido |
| `GET /{endpointId}/health` | idem | `{"jobs": {completed, failed, in_progress, queued}, "workers": {...}}` |
| `POST /{endpointId}/cancel/{jobId}` | idem | tira um job **da fila** antes de rodar; responde `{"id", "status": "COMPLETED"}` (job em execução → 400; desconhecido → 404) |

Detalhes de tradução:

- `webhook` chega como **string** no topo do corpo (protocolo RunPod) e é
  movido para `input.webhook.url` internamente.
- O backend RunPod não envia `project_id`; o worker usa o default
  `RUNPOD_DEFAULT_PROJECT_ID` (default `"default"`).
- O `output` (no status e no webhook) **replica o dict do worker
  `ltx-2.3-serverless`**: `{job_id, comfy_prompt_id, video_url, last_frame_url,
  image_sha, parameters{prompt, negative_prompt, duration_seconds, fps,
  audio_start_seconds, lora_strength, first_frame_strength, cfg,
  decode_tile_size, enable_prompt_enhance, base_sigmas, refine_sigmas},
  execution_seconds}` — zero mudança no backend.
- O webhook de conclusão é entregue no **formato RunPod**:
  `{"id": "<jobId>", "status": "COMPLETED"|"FAILED", "output": {...}, "error": null}`.
- Como o RunPod, jobs por essas rotas **não** recebem `job.started`.
- `API_TOKEN` continua valendo: configure o backend para enviar
  `Authorization: Bearer <API_TOKEN>` (o RunPod proxy também usa Bearer).
- **Fila FIFO (como o proxy RunPod)**: pode enviar vários vídeos seguidos —
  enquanto um job está na GPU, os próximos entram na fila e recebem
  `{"id", "status": "IN_QUEUE"}`; um dispatcher único executa um por vez, na
  ordem de chegada. A fila vive em memória (reinício do worker descarta os
  pendentes — acompanhe por `GET /{endpointId}/health` e `/status/{jobId}`).
  Limite via `MAX_QUEUE_SIZE`; estourou, responde **409** (`"fila cheia"`).
  Cancelamento de job pendente via `POST /{endpointId}/cancel/{jobId}` (o job
  cancelado fica `COMPLETED` com output nulo, como no RunPod, e dispara o
  webhook de conclusão).
- `project_id` do job (usado no caminho MinIO de saída) sai de
  `RUNPOD_DEFAULT_PROJECT_ID` quando o backend não envia.

## Webhook

Eventos `job.started` (se `WEBHOOK_STARTED=1`), `job.completed`, `job.failed`:

```json
{
  "event": "job.completed",
  "job_id": "...", "project_id": "...", "status": "completed",
  "status_url": "https://minio/.../status.json?...",
  "timestamp": "2026-10-26T12:00:00+00:00",
  "result": {
    "job_id": "...", "project_id": "...", "comfy_prompt_id": "...",
    "video_url": "https://minio/.../video.mp4?...",
    "last_frame_url": "https://minio/.../last_frame.png?...",
    "image_sha": "...",
    "parameters": { "width": 704, "height": 1280, "duration_seconds": 18.0,
      "fps": 24, "audio_start_seconds": 0.0, "seed": 42,
      "lora_strength": 0.7, "image_strength": 1.0,
      "enable_prompt_enhance": false, "decode_tile_size": 512,
      "temporal_size": 48, "temporal_overlap": 16 },
    "execution_seconds": 512.3
  },
  "error": null,
  "execution_seconds": 512.4,
  "parameters": { "width": 704, "height": 1280, "duration_seconds": 18.0, "fps": 24,
    "audio_start_seconds": 0.0, "seed": 42, "lora_strength": 0.7, "image_strength": 1.0,
    "enable_prompt_enhance": false, "decode_tile_size": 512, "temporal_size": 48, "temporal_overlap": 16 },
  "origin": "app"
}
```

Assinatura: header `X-Webhook-Signature: sha256=<HMAC-SHA256 do body>` quando
`WEBHOOK_SECRET` está definido. Hosts permitidos via `WEBHOOK_ALLOWED_HOSTS`
(fallback: host de `WEBHOOK_URL`). 5 tentativas com backoff. Com
`PERSIST_JOB_STATUS=1` o estado do job também é espelhado em `status.json` no
MinIO (fallback caso o webhook falhe).

## Variáveis de ambiente

| Variável | Obrigatória | Default | Função |
|---|---|---|---|
| `MINIO_ENDPOINT` (ou `S3_ENDPOINT`) | sim | — | endpoint S3/MinIO |
| `MINIO_BUCKET` (`S3_BUCKET`) | sim | — | bucket de resultados |
| `MINIO_ACCESS_KEY` / `MINIO_SECRET_KEY` | sim | — | credenciais (`S3_ACCESS_KEY_ID`/`S3_SECRET_ACCESS_KEY`) |
| `MINIO_REGION` | não | `us-east-1` | região S3 |
| `MINIO_OUTPUT_PREFIX` | não | `ltx-ia2v/results` | prefixo de saída |
| `MINIO_PRESIGN_EXPIRES_SECONDS` | não | `86400` | validade das URLs presigned |
| `MINIO_ALLOWED_HOST` | não | host do endpoint | allowlist de entrada |
| `MAX_INPUT_BYTES` | não | `104857600` | limite de download de input |
| `WEBHOOK_URL` | não | — | webhook global (job pode sobrescrever) |
| `WEBHOOK_SECRET` | não | — | ativa assinatura HMAC |
| `WEBHOOK_ALLOWED_HOSTS` | não | — | allowlist de hosts de webhook |
| `WEBHOOK_STARTED` | não | `0` | envia `job.started` |
| `WEBHOOK_RETRIES` / `WEBHOOK_TIMEOUT` | não | `5` / `10` | entrega do webhook |
| `PERSIST_JOB_STATUS` | não | `0` | espelha `status.json` no MinIO |
| `API_TOKEN` | não | — | Bearer token da API (sem env = API aberta) |
| `MAX_QUEUE_SIZE` | não | `10` | limite da fila das rotas RunPod (`0` = ilimitada); estourou → 409 |
| `RUNPOD_DEFAULT_PROJECT_ID` | não | `default` | `project_id` para jobs do backend Runpod (que não envia) |
| `RUNSYNC_WAIT_SECONDS` | não | `85` | quanto `/{endpointId}/runsync` espera bloqueado |
| `COMFYUI_PORT` | não | `8188` | porta do ComfyUI (WebSocket de progresso) |
| `MODELS_ROOT` | não | `/data` | volume persistente dos modelos |
| `LTX23_GGUF_QUANT` | não | `Q4_K_M` | quant do DiT (`Q5_K_M`, `Q6_K`) |
| `HF_TOKEN` | não | — | token HF (repos públicos não exigem) |
| `LOG_VRAM_PEAK` | não | `0` | loga pico de VRAM por job |
| `COMFY_TIMEOUT_SECONDS` | não | `21600` | timeout de execução por job |

## Parâmetros de decode (16 GB)

O `VAEDecodeTiled` (nó 316) sai da imagem com `512 / 64 / 48 / 16`
(tile/overlap/temporal/temporal_overlap) — perfil que eliminou o OOM e o
artefato de tremida temporal em GPU de 16 GB. `overlap` é fixo; os demais
aceitam override por job com mínimos seguros.

## Testes

```bash
python3 ltx-2.3-16gb-serverless/tests/test_workflow_api.py
python3 ltx-2.3-16gb-serverless/tests/test_serverless_contract.py
python3 ltx-2.3-16gb-serverless/tests/test_runpod_compat.py
python3 ltx-2.3-16gb-serverless/tests/test_queue.py
python3 ltx-2.3-16gb-serverless/tests/test_dashboard_progress.py
python3 ltx-2.3-16gb-serverless/tests/test_face_fix.py
```
