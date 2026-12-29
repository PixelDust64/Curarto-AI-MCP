# curator — Guia Completo em Português (PT-BR)

> **English Documentation (Default):** [../README.md](../README.md) · [Collection & Cookies](COLLECTION_AND_COOKIES.md) · [Architecture & Hardware](ARCHITECTURE_AND_HARDWARE.md)

O **`curator`** é uma plataforma web *local-first* para coleta (scraping), segmentação, deduplicação e curadoria de datasets visuais complexos (como coleções de arte de redes sociais de 100 GB+ com metadados heterogêneos).

Por padrão, a interface abre em **Inglês (`EN`)** para atender ao público geral, e possui um seletor **`EN` / `PT-BR`** no topo da tela (e também dentro do aviso inicial) que traduz instantaneamente todas as abas.

---

## Instalação e Execução Rápida (Linux)

```bash
# 1. Inicie diretamente (na primeira execução já cria o ambiente Python 3.11, baixa
#    PyTorch CUDA/CPU, ONNX Runtime, Hydra pyvips, YOLO/SAM/OCR, scrapers e compila a UI):
./run.sh

# Ou execute o instalador completo separadamente:
./install.sh

# Utilitário unificado de diagnóstico e reparo:
./repair.sh status     # Verifica todas as pilhas (PyTorch, ONNX, Hydra, YOLO/SAM, Banco)
./repair.sh all        # Repara automaticamente banco SQLite, PyTorch CUDA, Hydra e ONNX
./repair.sh gpu        # Detecta GPU/PCIe e mede benchmark FP32/FP16/BF16

# Para o servidor:
./stop.sh
```

---

## Funcionalidades Implementadas (Fases 0 e 1)

1. **Extração e Segmentação Inteligente de Links (`Coleta & Links`):**
   - Aceita texto livre colado ou upload de `.txt`, `.csv`, `.json` e `.html`.
   - Normaliza links alternativos (`fxtwitter.com`, `vxtwitter.com`, `twitter.com` → `x.com`; `old.reddit.com` → `reddit.com`).
   - Classifica cada URL por plataforma e tipo (`profile`, `post`, `thread`, `subreddit`, `stories`, `highlights`, `search`, `tag_search`, `collection`, `media`).
2. **Dois Motores Integrados (`gallery-dl` + 9 Adaptadores Nativos de Booru):**
   - `gallery-dl` (upstream oficial em `https://codeberg.org/mikf/gallery-dl`) rodando em subprocesso isolado com `--write-metadata` e archive SQLite incremental.
   - 9 adaptadores nativos herdados da cobertura do Dataset-Curation-Tool: `e621`, `e926`, `danbooru`, `gelbooru`, `safebooru`, `rule34`, `konachan`, `yandere` e `generic-json`.
3. **Gestão de Cookies, Rotação e Anti-Bloqueio (`Cookies & Credenciais` / `Jobs & Anti-Bloqueio`):**
   - Perfis múltiplos por plataforma com prioridade (`cookies.txt` Netscape, JSON do Cookie-Editor, navegador local ou API key).
   - Validação de cookies essenciais (`auth_token`+`ct0` no X, `sessionid` no Instagram) e expiração.
   - Concorrência máxima de 1 worker por plataforma, *jitter* aleatório entre requisições e itens, *cooldown* automático em HTTP 429 e rotação para a próxima credencial se uma sessão expirar.
4. **Atualização Automática de Scrapers ao Iniciar:**
   - Atualiza `gallery-dl` e `yt-dlp` em segundo plano a cada inicialização (configurável em `Hardware, Scrapers & Workspace`, nos canais PyPI `stable` ou Codeberg `nightly`).
5. **Divisão do Workspace (`workspace/`):**
   - Pastas separadas para `sandbox/<job_id>/`, `captures/<job_id>/`, `secrets/cookies/`, `archives/`, `annotations/`, `state/`, `subsets/` e `library/raw/`, permitindo deixar o banco SQLite no disco `ext4` e apontar `library` para outro disco maior (ex.: `/mnt/Linux`).

---

## ⚠️ Aviso Legal, Licenças de Terceiros e Risco de Banimento

> **LEIA COM ATENÇÃO ANTES DE CONTINUAR:**
>
> 1. **Risco de Restrição ou Banimento de Conta:** O uso de contas pessoais, cookies de sessão (`auth_token`, `ct0`, `sessionid`, `PHPSESSID`, etc.), leitura de cookies do navegador ou tokens para web scraping automatizado pode violar os Termos de Serviço de diversas plataformas (como X/Twitter, Instagram, Pixiv, Reddit, entre outras). Mesmo com intervalos aleatórios (*jitter*) e baixa concorrência, **essas plataformas podem aplicar bloqueios temporários, checkpoints de segurança, shadowban ou banimento permanente na conta utilizada**.
> 2. **Proteja sua Conta Principal:** **Nunca utilize uma conta pessoal principal ou insubstituível** para tarefas de scraping automatizado. O usuário deve estar plenamente ciente desse risco antes de prosseguir.
> 3. **Sem Contorno de CAPTCHAs:** O `curator` **jamais** tenta resolver ou burlar CAPTCHAs ou desafios anti-bot. Se uma plataforma exigir verificação humana, ela é pausada automaticamente na fila e um alerta é exibido para que você decida como proceder no próprio navegador.
> 4. **Uso Responsável:** Respeite os direitos dos artistas, solicitações de remoção (*opt-out*), remoção de dados pessoais sensíveis (PII) e políticas de cada fonte.
> 5. **Bibliotecas, Modelos e Crawlers de Terceiros:** Como a ferramenta reúne bibliotecas, modelos de IA/visão e crawlers externos, nem todos os elementos importáveis ou baixáveis são compatíveis com a mesma licença do `curator` (MIT). Alguns modelos, pesos ou ferramentas não acompanham o repositório e precisam ser baixados separadamente na aba **Models & Environments** (após verificar suas respectivas licenças).

Na primeira abertura do sistema, um **Modal de Ciência de Risco** exige confirmação explícita antes do uso, podendo ser reaberto a qualquer momento pelo botão **⚠ Aviso de Risco** no cabeçalho.
