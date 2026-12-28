# Curator — Guia Completo de Uso por API REST & SSE

> **Base URL local:** `http://127.0.0.1:7870` (ou via rede local: `http://172.26.202.144:7870`)  
> **Documentação interativa (Swagger / OpenAPI):** `http://172.26.202.144:7870/docs` · Schema JSON: `/openapi.json`  
> **Referência de plataformas & entropia:** [PLATFORMS_SCHEMA_AND_ENTROPY.md](file:///home/lsd/Projetos/curator/docs/PLATFORMS_SCHEMA_AND_ENTROPY.md)  
> **Automated Agent Workflow (EN):** [AGENT_PREFLY_WORKFLOW.md](file:///home/lsd/Projetos/curator/docs/AGENT_PREFLY_WORKFLOW.md)

---

## 1. Saúde, Sistema & Eventos em Tempo Real (SSE)

| Método | Rota | Descrição |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Status do servidor, caminhos do workspace/DB e contagem de assets ativos |
| `GET` | `/api/dashboard` | Resumo completo (mídias, espaço em disco, jobs recentes, GPUs, runtimes ML, scrapers) |
| `GET` / `PATCH` | `/api/settings` | Lê ou atualiza `workspace/config/settings.yaml` |
| `GET` | `/api/events` | Stream **SSE** (`text/event-stream`) com eventos em tempo real (`job`, `job_log`, `assets_ingested`, `prefly`, `prefly_lab`, `tools`, `alert`) |

```bash
curl -s http://172.26.202.144:7870/api/health
```

---

## 2. Classificação de Links & Jobs de Coleta

### 2.1 Classificar URLs antes de coletar
```bash
curl -X POST http://172.26.202.144:7870/api/classify \
  -H "Content-Type: application/json" \
  -d '{"text": "https://t.me/durov\nhttps://pawchive.pw/patreon/user/102045978?q="}'
```

### 2.2 Iniciar Job de Coleta (`POST /api/jobs/collect`)
Campos principais de `options`:
- `max_items`: inteiro (`0` = **ilimitado / todas as páginas**; padrão na UI `100`).
- `force_engine`: `"gallery-dl"` | `"playwright-firefox"` | omitir para `Auto`.
- `use_archive`: `true` | `false` (pula posts já arquivados).
- `x_media_only`: `true` | `false` (em perfis do X, foca em `/media`).
- `sleep_request`: `[min_s, max_s]` (ex.: `[1.0, 2.5]`).
- `image_optimization` *(opcional, desligado por padrão)*:
  - `enabled`: `true`
  - `only_above_px`: `0` (só processa se maior lado > X px)
  - `only_above_mb`: `0` (ou se tamanho > Y MB)
  - `max_dimension_px`: `0` (downscale proporcional LANCZOS)
  - `format`: `"keep"` | `"auto"` | `"webp"` | `"jpg"` | `"png"`
  - `quality`: `40..100` (`88`)
  - `alpha_mode`: `"preserve"` | `"flatten_white"` | `"flatten_black"`
  - `flatten_layers`: `true` (limpa `.tiff`/`.bmp` e metadados EXIF/XMP/8BIM; **nunca altera `.psd`**)

```bash
curl -X POST http://172.26.202.144:7870/api/jobs/collect \
  -H "Content-Type: application/json" \
  -d '{
    "name": "Pawchive Full Pager",
    "urls": ["https://pawchive.pw/patreon/user/102045978?q="],
    "options": {
      "max_items": 0,
      "force_engine": "playwright-firefox",
      "use_archive": true,
      "image_optimization": {
        "enabled": true,
        "only_above_px": 2048,
        "max_dimension_px": 0,
        "format": "keep",
        "alpha_mode": "preserve"
      }
    }
  }'
```

### 2.3 Acompanhar & Controlar Jobs
| Método | Rota | Descrição |
| :--- | :--- | :--- |
| `GET` | `/api/jobs` | Lista jobs recentes |
| `GET` | `/api/jobs/{job_id}` | Detalhes, itens e últimos 150 logs |
| `GET` | `/api/jobs/{job_id}/items/{item_id}/capture` | Log bruto completo do subprocesso |
| `POST` | `/api/jobs/{job_id}/pause` | Pausa o job |
| `POST` | `/api/jobs/{job_id}/resume` | Retoma itens pausados/com falha |
| `POST` | `/api/jobs/{job_id}/cancel` | Cancela o job |

---

## 3. Biblioteca (`Library`), Filtro `< 256px`, Pixel-Flatten & Exclusão

### 3.1 Listar e Filtrar Assets (`GET /api/assets`)
Query params:
- `platform`, `author`, `q` (busca em tags/texto/autor), `media_type` (`image` | `video` | `audio`)
- `res_mode`: `"all"` | `"below"` (apenas com `width < res_threshold` **ou** `height < res_threshold`) | `"above"` (oculta imagens abaixo do limite)
- `res_threshold`: inteiro (padrão **`256`**)
- `limit` (`1..240`, padrão `60`), `offset`

```bash
# Listar apenas imagens com largura ou altura menor que 256px
curl -s "http://172.26.202.144:7870/api/assets?res_mode=below&res_threshold=256&limit=60"
```

### 3.2 Print Puro de Pixels & Limpeza de Metadados na Library (`POST /api/assets/optimize`)
Aplica limpeza de XMP/8BIM em PNGs, EXIF/miniaturas em JPGs, remoção de alpha opaco falso e downscale opcional nos arquivos já baixados (mantém `.psd` e `.json` externos intactos):

```bash
curl -X POST http://172.26.202.144:7870/api/assets/optimize \
  -H "Content-Type: application/json" \
  -d '{
    "format": "keep",
    "quality": 88,
    "alpha_mode": "preserve",
    "only_above_mb": 2.0
  }'
```
*(Opcional: passe `"asset_ids": [1, 2]` para restringir a itens específicos).*

### 3.3 Excluir Imagens & Desfazer (`POST /api/assets/delete` e `POST /api/assets/undo`)
- Por seleção explícita: `{"asset_ids": [10, 11], "permanent": false}`
- Por resolução mínima: `{"below_px": 256, "permanent": false}` *(aceita filtros opcionais `platform`, `author`, `q`)*
- `permanent: false` (padrão) move para `workspace/sandbox/library_trash/` e permite restaurar com:

```bash
curl -X POST http://172.26.202.144:7870/api/assets/undo
```

---

## 4. Atualização de Scrapers (`gallery-dl`, `yt-dlp`, `playwright` + Firefox)

| Método | Rota | Descrição |
| :--- | :--- | :--- |
| `GET` | `/api/tools` | Versões instaladas e revisão do Firefox do Playwright |
| `POST` | `/api/tools/update?channel=stable` | Atualiza todos os scrapers (`stable` ou `nightly`) |
| `POST` | `/api/tools/update?channel=stable&package=playwright` | Atualiza apenas o `playwright` + executa `playwright install firefox` |

---

## 5. Provedores Locais/Externos (`External Models & Providers`)

| Método | Rota | Descrição |
| :--- | :--- | :--- |
| `GET` | `/api/providers` | Lista provedores configurados (chaves mascaradas) |
| `POST` | `/api/providers` | Registra novo provedor (`local_openai`, `remote_openai`, `openai_cloud`, etc.) |
| `POST` | `/api/providers/{provider_id}/test` | Testa conectividade `/models` e latência |
| `DELETE` | `/api/providers/{provider_id}` | Remove provedor |

```bash
curl -X POST http://172.26.202.144:7870/api/providers \
  -H "Content-Type: application/json" \
  -d '{
    "name": "LM Studio Local (inkling-2-mini-uncensored)",
    "provider_type": "local_openai",
    "location": "local",
    "base_url": "http://172.26.202.144:1234/v1",
    "model_id": "inkling-2-mini-uncensored"
  }'
```

---

## 6. `✈ Pre-Fly`: Inferência, Quarentena, Análise VLM & Treino/Tuning

### 6.1 Inferência e Triagem na Library
| Método | Rota | Descrição |
| :--- | :--- | :--- |
| `GET` | `/api/prefly/status` | Checkpoints disponíveis, `default_batch_size`, status da varredura e resumo por categoria |
| `POST` | `/api/prefly/run` | Inicia inferência (`{"models": ["siglip384", "dinov2_large"], "batch_size": 64}`) |
| `POST` | `/api/prefly/stop` | Interrompe a inferência em execução |
| `GET` | `/api/prefly/results?filter_mode=slop&category=all&limit=300` | Lista resultados (`slop` \| `consensus_slop` \| `disagree` \| `all`) |
| `POST` | `/api/prefly/quarantine` | Move selecionados para `sandbox/prefly_by_category/<cat>/` |
| `POST` | `/api/prefly/mark-art` | Mantém original na Library e copia para `sandbox/prefly_by_category/Realartworks/` |
| `POST` | `/api/prefly/undo` | Desfaz a última quarentena ou `mark-art` |

### 6.2 Lab: Análise VLM Local (`.txt` + JSON de Preferências) & Treino/Tuning
| Método | Rota | Descrição |
| :--- | :--- | :--- |
| `GET` | `/api/prefly/lab/status` | Estado do dataset, último relatório VLM e último relatório de treino |
| `POST` | `/api/prefly/lab/analyze` | Roda análise 2-passes no provedor local (`.txt` humano + `.json` ordenado + `multilabel_manifest.json`) |
| `POST` | `/api/prefly/lab/analyze/stop` | Para a análise VLM em andamento |
| `POST` | `/api/prefly/lab/train` | Roda validação 50/50 + tuning + treino final (`multiclass` ou `multilabel`) |
| `POST` | `/api/prefly/lab/train/stop` | Para o treino sem corromper os `.pt` ativos |

```bash
# 1) Disparar análise VLM com JSON de preferências ordenado usando o provider cadastrado
curl -X POST http://172.26.202.144:7870/api/prefly/lab/analyze \
  -H "Content-Type: application/json" \
  -d '{
    "provider_id": "bedce2af53",
    "overwrite": false,
    "max_images": 0,
    "secondary_threshold": 0.55,
    "concurrency": 2
  }'

# 2) Treinar e tunar em modo Multi-Label (Sigmoid + ajuste de limiares 50/50)
curl -X POST http://172.26.202.144:7870/api/prefly/lab/train \
  -H "Content-Type: application/json" \
  -d '{
    "models": ["siglip384", "dinov2_large"],
    "mode": "multilabel",
    "epochs": 200,
    "dropout": 0.35,
    "use_vlm_multilabel": true,
    "batch_size": 128
  }'

# 3) (Opcional) Alterar o batch_size padrão (8..512, padrão 64) usado na inferência e treino
curl -X PATCH http://172.26.202.144:7870/api/settings \
  -H "Content-Type: application/json" \
  -d '{"prefly": {"batch_size": 128}}'
```
