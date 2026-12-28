# Curator — Schema-Aware Platform Reference, Universal Pagination Strategy & Data Entropy Guide

> **Escopo:** Documentação técnica de todas as plataformas atualmente registradas no `curator` (`backend/curator/collect/platforms.py`, `classifier.py`, `gallery_dl_runner.py`, `booru_runner.py`, `playwright_runner.py`), detalhando esquema de URLs, modelo de paginação, armadilhas de qualidade, entropia esperada (ruído/slop %) e nível de confiança operacional.  
> **Guia de uso por API:** [API_USAGE_GUIDE.md](file:///home/lsd/Projetos/curator/docs/API_USAGE_GUIDE.md)

---

## 1. Arquitetura Universal Anti-Falha para Paginação (Todos os Casos)

Quando um extrator falha ou trava no meio de um perfil com dezenas de páginas, quase sempre ocorre por uma de 5 causas. Esta é a estratégia universal adotada no `curator` para cobrir **qualquer site** sem depender de um único mecanismo:

### Os 5 Modos de Falha de Paginação e Como Prevenir

1. **Corte silencioso por limite padrão (`max_items = 100` / `--range 1-100`):**
   - Perfis multi-página param após ~2 páginas se o limite da UI estiver em `100`.
   - **Prevenção:** usar `max_items = 0` (botão **`0 (All)`**) para varrer todas as páginas e emitir aviso explícito no log quando `max_items` interromper uma coleta.
2. **Armadilha de página incompleta (`len(page_items) < batch_size`):**
   - APIs baseadas em *offset* (`?o=0, 50, 100...`) às vezes retornam 48 ou 49 itens em uma página (posts deletados/ocultos). Extratores ingênuos interpretam `< 50` como "fim da lista".
   - **Prevenção:** só encerrar a paginação quando **uma página retornar `0` itens novos** (ou `0` posts inéditos após deduplicação de IDs) **e** não houver link `"Next"` no DOM.
3. **Loop infinito por página repetida / botão "Next" circular:**
   - Alguns sites apontam `Next` para a mesma URL, para `#`, ou reordenam itens dinamicamente.
   - **Prevenção (3 travas):**
     1. `visited_pages: set[str]` (nunca revisita uma URL normalizada já percorrida);
     2. `seen_post_ids / seen_media_urls` (se uma página inteira trouxer `0` itens inéditos, encerra);
     3. Teto de segurança (`max_pages`, ex.: `120` para listagens paginadas, `30` para fallback genérico) para evitar loops infinitos.
4. **Híbrido Scroll + Paginação Clássica (SPAs e SSRs):**
   - Sites modernos misturam *lazy-load* na página atual com botão `"Next"` / `?page=2` / `?o=50` ao final da grade.
   - **Prevenção no `playwright-firefox`:** primeiro executa *scroll* incremental até estabilizar o DOM da página atual (`stagnant >= 3`); **em seguida** procura `a[rel="next"]`, `aria-label*="next"`, botões `Next / > / »` ou incremento de offset (`?o=`, `?page=`) para avançar à página seguinte.
5. **Fallback entre Motores (`gallery-dl` ↔ `playwright-firefox`):**
   - Quando a API JSON de um site muda ou bloqueia `User-Agent` CLI, o mesmo link pode ser alternado em **Job Settings → Engine** para `Playwright (Firefox Browser)` mantendo exatamente o mesmo `Ingestor`, `archive` e `asset_origins`.

---

## 2. Guia de Entropia de Dados & Nível de Confiança por Plataforma

Legenda:
- **Entropia (Ruído / Slop %):** proporção típica de conteúdo não-alvo em timelines gerais (memes, prints de UI, fotos IRL, texto, anúncios, thumbs ruins, WIPs). *Quanto maior, mais indispensável usar **`✈ Pre-Fly`** + filtro **`< 256px`**.*
- **Confiança da Coleta:** estabilidade técnica do scraper, preservação da resolução original e previsibilidade de bloqueios (`Alta` | `Média-Alta` | `Média` | `Baixa/Volátil`).

### 2.1 Redes Sociais & Microblogging

| Plataforma | Motor Padrão | Paginação | Auth / Cookies | Entropia Esperada (Slop %) | Qualidade & Armadilhas de Mídia | Confiança |
| :--- | :--- | :--- | :--- | :---: | :--- | :---: |
| **X / Twitter** (`x`) | `gallery-dl` (GraphQL/API) | Cursor GraphQL automático | **Obrigatório** (`auth_token`, `ct0`) p/ perfis | **Muito Alta (35%–70%)** | Mistura forte de reposts, prints de tweet, memes de reação, fotos IRL de câmera e artes. Links `pbs.twimg.com` exigem `name=orig` (já aplicado); `/media` reduz ruído textual, mas não elimina memes/fotos. | **Média** *(rate-limit e suspensão de contas secundárias; evite conta principal)* |
| **Instagram** (`instagram`) | `gallery-dl` | Cursor GraphQL automático | **Recomendado/Obrigatório** (`sessionid`) | **Alta (30%–60%)** | **Sofre de compressão agressiva JPEG**, limite típico de `1080px`–`1440px`, risco de baixar *thumbnails*/capas de Reels em vez do vídeo/frame limpo e muitos carrosséis com texto/promoções. | **Baixa/Média** *(anti-bot e checkpoints agressivos; exige intervalos longos `4.0–9.5s`)* |
| **Reddit** (`reddit`) | `gallery-dl` | Cursor `after=` (JSON API) | Opcional | **Alta (30%–65%)** | Subreddits misturam artes, cosplays/IRL, prints de celular, gráficos e crossposts. Imagens `i.redd.it` vêm em boa resolução; `preview.redd.it` às vezes cai em JPEG recomprimido se houver bloqueio. | **Alta** *(API pública previsível, baixa taxa de ban)* |
| **Bluesky** (`bluesky`) | `gallery-dl` / `playwright-firefox` | Cursor ATProto | Opcional (público) | **Média (20%–45%)** | Comunidade mais focada em arte que o X, porém com reposts de memes/prints e fotos pessoais. CDN `cdn.bsky.app` tem variante `feed_fullsize` (já forçada no Playwright; cuidado com `feed_thumbnail`). | **Alta** *(protocolo ATProto aberto e estável)* |
| **Tumblr** (`tumblr`) | `gallery-dl` | Offset/Timestamp API | Opcional | **Média-Alta (25%–55%)** | Muitos *reblogs* de GIFs reagindo a texto, capturas de tela antigas e artes recortadas. Blogs antigos às vezes servem resoluções `500px`/`1280px` menores que a original. | **Alta** |
| **Telegram** (`telegram`) | `playwright-firefox` | Cursor reverso `?before=<post_id>` | Opcional (`t.me/s/`); **Obrigatório (MTProto)** p/ privados | **Média (20%–50%)** | Canais públicos `t.me/s/` entregam texto completo + hashtags + maior JPEG servida pela web (`~1280–2560px`), mas **comprimem fotos**. Arquivos enviados como *Document/File* sem compressão não ficam acessíveis na prévia web anônima. | **Média-Alta** *(muito estável para canais públicos; limitado para privados/arquivos brutos)* |

---

### 2.2 Plataformas de Arte, Portfólios & Criadores

| Plataforma | Motor Padrão | Paginação | Auth / Cookies | Entropia Esperada (Slop %) | Qualidade & Armadilhas de Mídia | Confiança |
| :--- | :--- | :--- | :--- | :---: | :--- | :---: |
| **Pixiv** (`pixiv`) | `gallery-dl` | Offset/API | **Recomendado** (`PHPSESSID` p/ +18/perfis) | **Baixa (5%–15%)** | Excelente qualidade original (`ugoira`/PNG/JPG sem compressão extra). Principal ruído são tirinhas/mangás multi-página com muito texto, tabelas de comissão e rascunhos/doodles rápidos. | **Alta** |
| **ArtStation** (`artstation`) | `gallery-dl` | Paginação JSON (`page=`) | Opcional | **Muito Baixa (2%–8%)** | Altíssima pureza artística e resoluções grandes (`4k`+ / `large`). Pequeno ruído de folhas de UI de jogos, renders de *wireframe*/UV maps, *turntables* e banners de texto. No Playwright, exige troca de `smaller_square/medium` → `large`. | **Alta** |
| **Cara** (`cara`) | `gallery-dl` | API/Paginação | Opcional | **Muito Baixa (2%–10%)** | Portfólios limpos de artistas (foco anti-AI). Baixíssimo slop; eventual presença de fotos de bastidores/mesa de trabalho e WIPs. | **Média-Alta** |
| **DeviantArt** (`deviantart`) | `gallery-dl` | Offset/Cursor | Opcional (NSFW pede login) | **Média-Baixa (15%–30%)** | Mistura obras finalizadas com *stamps*, badges, bases/linearts, fotos de cosplay/natureza, prints de jogos e adotáveis com texto de tabela de preços. | **Média-Alta** |
| **FurAffinity** (`furaffinity`) | `gallery-dl` | Paginação `?page=` | **Recomendado** (`a`, `b` p/ adulto) | **Baixa-Média (10%–25%)** | Boas imagens originais, porém com *ref sheets* cheias de texto, banners YCH (*Your Character Here*) com tabelas e fotos eventuais de fursuits/IRL. | **Alta** |
| **Newgrounds** (`newgrounds`) | `gallery-dl` | Paginação JSON/HTML | Opcional | **Baixa (5%–15%)** | Arte e animação com baixa entropia; ocasional meme/shitpost de comunidade e banners de áudio/jogo. | **Alta** |
| **Inkbunny** (`inkbunny`) | `gallery-dl` | API/SID (`page=`) | **Recomendado** | **Baixa (8%–20%)** | Boa qualidade original; ruído principal vem de páginas de quadrinhos com muito texto e variações repetidas do mesmo desenho. | **Média-Alta** |
| **Kemono / Coomer** (`kemono`) | `gallery-dl` | Offset `?o=50` | Opcional | **Média (15%–35%)** | Preserva **originais sem recomprimir** e anexos pesados (`.psd`, `.clip`, `.zip`, `.tiff`). Alta incidência de arquivos não-imagem (roteados para `sandbox/`), fotos de referência IRL, WIPs, enquetes/avisos em print e duplicatas entre revisões. | **Média-Alta** |
| **Pawchive** (`pawchive`) | `gallery-dl` ou `playwright-firefox` (pager-aware) | Offset `?o=50` (`batch=50` na API v1) | Opcional (`favorites` exige cookies) | **Média (15%–35%)** | Estrutura semelhante ao Kemono (`/api/v1/{service}/user/{id}`): entrega arquivo original em `file.pawchive.pw/data/...` + anexos. Particularidades: posts com `has_full=false` têm apenas preview incompleto; `gallery-dl` pode cortar em `100` se `max_items` não for `0`, ou parar se uma página da API devolver `< 50` itens (contornado pelo modo pager-aware do `playwright-firefox`). | **Média-Alta** |

---

### 2.3 Boorus Nativos (APIs JSON Estruturadas) & Banco de Fotos

| Fonte | Motor Padrão | Paginação | Auth / API Key | Entropia Esperada (Slop %) | Qualidade & Armadilhas de Mídia | Confiança |
| :--- | :--- | :--- | :--- | :---: | :--- | :---: |
| **Danbooru** (`danbooru`) | `booru` | `page=` (máx 100/req) | Opcional (anônimo máx 2 tags) | **Muito Baixa (2%–8%)** | Curadoria humana rígida de tags e qualidade; raramente entra foto/print indesejado. Tags categorizadas (`artist`, `character`, `copyright`, `general`, `meta`) alimentam sidecars `.txt` excelentes. | **Muito Alta** |
| **e621 / e926** (`e621`, `e926`) | `booru` | `page=` (máx 320/req) | Opcional (`login` + `api_key`) | **Muito Baixa (3%–10%)** | Tags estruturadas por categoria; `e926` é espelho SFW. Baixíssimo ruído; filtrar `animated` ou `-comic` reduz ainda mais texto/quadrinhos. Exige `User-Agent` descritivo (já automático). | **Muito Alta** |
| **Konachan / Yande.re** (`konachan`, `yandere`) | `booru` | `page=` (máx 100/req) | Não necessária | **Muito Baixa (1%–6%)** | Foco em *scans* de alta resolução e ilustrações anime limpas; excelente integridade de resolução. | **Alta** |
| **Safebooru** (`safebooru`) | `booru` | `pid=` (base 0) | Não necessária | **Baixa (5%–15%)** | Boa base SFW, mas menos moderada que Danbooru (ocasionais edições simples/memes anime). | **Alta** |
| **Gelbooru / Rule34** (`gelbooru`, `rule34`) | `booru` | `pid=` (base 0) | Recomendado (`user_id` + `api_key` se API exigir) | **Média-Baixa (12%–30%)** | Moderação mais permissiva: maior presença de **AI slop**, edições de baixa qualidade, imagens `< 256px` / thumbs reupadas e *captions* em imagem. Recomenda-se usar filtro `score:>20` ou `Pre-Fly` + filtro `< 256px`. | **Alta** |
| **Pexels** (`pexels`) | `gallery-dl` | Paginação busca/coleção | Opcional | **Zero p/ Foto / 100% p/ Ilustração** | Fotos profissionais de alta resolução (`1600px+` ou original). Se o dataset alvo for *ilustração/arte*, Pexels gera 100% de fotos IRL; se o alvo for *fotografia*, entropia é mínima (`< 3%`). | **Média-Alta** *(sensível a burst sem delay)* |
| **Other (`gallery-dl` 270+ sites)** | `gallery-dl` | Específica do extrator | Variável | **Variável (10%–70%)** | Sempre testar com `max_items = 10` primeiro e verificar se o extrator entrega arquivo original ou preview HTML. | **Variável** |

---

## 3. Fluxo Recomendado por Perfil de Entropia

1. **Fontes de Alta Entropia (`X/Twitter`, `Instagram`, `Reddit`, `Telegram`, `Kemono/Pawchive`):**
   - **Coleta:** se quiser todas as páginas de um perfil/canal, defina `Max items = 0 (All)`. Para evitar guardar `.png` exportado de PSD com XML pesado ou JPEGs de câmera cheios de EXIF, use **Pixel Flatten & Metadata Clean** (`Keep Format`) na coleta ou depois na **Library**.
   - **Pós-coleta:**
     1. Na **Library**, filtre `Lado mín. < 256px` (ou `512px` para Instagram/X) e remova ícones/thumbs minúsculos.
     2. Rode o **`✈ Pre-Fly`** (`SigLIP-384` + `DINOv2-Large`) para separar `memes_comics_shitpost`, `screenshots_ui`, `charts_infographics_text`, `photos_people_irl`, `photos_animals`, `randomobjects` e `products_books_packaging` em quarentena no `sandbox/prefly_by_category/`.
2. **Fontes de Baixa Entropia (`Danbooru`, `e621`, `ArtStation`, `Pixiv`, `Konachan`):**
   - Foque no filtro de resolução mínima (`>= 512px`) e use o `Pre-Fly` principalmente como auditoria de segurança para pescar *charts*/tabelas de comissão/tirinha com muito texto.
