# Plan: ett aktuellt kunskapsindex för DES-chatboten

*Förslag, 7 december 2026. Inget är byggt eller driftsatt. Underlaget är en läskontroll av produktionen på ICE samma dag (`kubectl get`, port-forward till Qdrant, enbart läsanrop) och en genomgång av koden i det här repot.*

## Mål

Chatboten på digitalearth.se ska kunna svara om DES tjänster, ImintEngine och SDL:s notebooks med källhänvisning, och indexet ska hållas aktuellt utan handpåläggning.

## Nuläge

**Driften** (namespace `prithvi-training-default`):

- `rag-api` 1/1 kör avbildningen `tobiasedman/des-chatbot-api:latest`, senast omstartad 2026-03-30.
- `qdrant` 1/1, `vllm-mistral` 1/1 och `kg-neo4j` 1/1 kör.
- `vllm-mistral` är pinnad produktion och ska inte röras.

**Ingen schemalagd indexering.**

- Det finns ingen CronJob eller Job för chatboten, varken i klustret eller i `k8s/`.
- `schedule: weekly/daily` i `backend/curated_sources.yaml` är bara text.

**Indexeraren kan inte läsa de källor som är konfigurerade.**

- `backend/indexer.py` har kommandona `wordpress`, `stac`, `markdown` och `all`.
- Det finns inget `curated`-kommando, fast `curated_sources.yaml` hänvisar till `python indexer.py curated`.
- Det finns ingen källtyp för GitHub-repon eller notebooks.
- Punkterna saknar tidsstämpel, så det går inte att se hur färskt indexet är.

**Produktionsindexet** `des_knowledge` (standardvärdet i `config.py`; `rag-api` sätter ingen `COLLECTION_NAME`) har 1 550 punkter:

| Innehåll | Punkter |
|---|---|
| Forskningspublikationer (`type: publication`, doi.org och Scopus, utgivna t.o.m. 2026) | 1 546 |
| Plattformsbeskrivningar (`type: platform`): "Om DES", "openEO på DES", "DES STAC", "IMINT Engine" | 4, en var |
| Sidor från digitalearth.se (`type: wordpress`) | 0 |
| DES community-repo (tutorials, notebooks) | 0 |
| ImintEngine utöver beskrivningen ovan | 0 |

**Var indexet kommer ifrån vet vi inte.** Det matchar varken utgångsdatan i `data/raw/` (`des_chunks.json` med 168 delar, `des_content.json` med 340 poster: sidor, inlägg, analyzers) eller det som `indexer.py` producerar. Det byggdes troligen i slutet av mars 2026: källfilen ändrades 2026-03-26 och API:t startades om 2026-03-30. Det är en slutsats, inte något som syns i datan.

**Två samlingar till används inte.** `imint-engine` (1 496 punkter ur 119 filer) och `des-chatbot` (117 punkter ur 19 filer) är kodindex med fält som `repo`, `file_path` och `signature`. `rag.py` och `graph_rag.py` söker bara i `COLLECTION_NAME`, så chatboten använder dem inte.

## Förslag

### Steg 0: Säkra och spåra nuläget

1. Ta en Qdrant-snapshot av `des_knowledge` innan något ändras.
2. Ta reda på vilket skript som byggde publikationsdelen. Kandidater är KG-exporten i `data/raw/kg_export.json` eller ett skript i ett annat repo.
3. Publikationerna byggs om med det skriptet som en egen källa i indexeraren (beslut 1). Första nya indexet byggs först när skriptet är hittat och inlagt, så att chatboten inte tappar forskningsunderlaget.

### Steg 1: Indexeraren

1. **Kommandot `curated`** läser `curated_sources.yaml` (tier 1 och 2) och hoppar över allt i `tier3_blocked`.
2. **Källtypen `github`:**
   - Grund kloning (`git clone --depth 1`) på en angiven ref, inte GitHub-API:t. Det undviker gränsen på 60 anrop i timmen utan token.
   - `include`/`exclude`-mönster som i konfigurationen.
   - `.md` läses i sin helhet.
   - `.py` ger bara modul-, klass- och funktions-docstrings, via `ast`.
   - `.ipynb` ger markdown-celler och rubriker via `nbformat`, inga utdata och ingen kod.
   - Repon utan licensfil hoppas över och loggas.
3. **WordPress:** verifiera `index_wordpress` mot `digitalearth.se/wp-json/wp/v2` och ta reda på varför inga sidor finns i produktion.
4. **Metadata per punkt:** `indexed_at`, `source_type`, `repo`, `path`, `ref` (commit-SHA), `licence` och `status`, till exempel `experimental`. Då går det att visa färskhet och märka svar.
5. **Rensning per källa:** ta bort källans gamla punkter innan nya laddas, så att borttagna filer försvinner ur indexet.
6. **Enhetstester** för notebook-, docstring- och mönstertolkningen.

### Steg 2: Källor

Bara publika, licensierade källor. Inget från privata repon eller interna dokument.

| Källa | Innehåll | Status |
|---|---|---|
| digitalearth.se (WordPress) | Alla sidor och inlägg | – |
| explorer.digitalearth.se/stac | Dataset | – |
| `DigitalEarthSweden/digital-earth-sweden-community` | Tutorials, workshop-material, MOOC | – |
| ImintEngine | README, `docs/`, `config/analyzers.yaml`, docstrings i analyzers. I dag `TobiasEdman/imintengine`; URL:en byts när repot flyttas till DigitalEarthSweden. `imint/training/` och tester undantas som nu. | `experimental` |
| SDL 3.0:s fall-notebooks: `DigitalEarthSwedenExperimentalLab/imintengine`, `space-datalab-metafilter`, `ornskoldsvik-flood-sar-poc` | Markdown-cellerna | `experimental`; först när notebook-PR:erna är sammanslagna och publicerade |
| SDL:s slutrapport (SDL 1.0–3.0) | Den publicerade versionen | – |
| Publikationer | Byggs om med skriptet från steg 0 | – |

`schedule` i `curated_sources.yaml` sätts till `weekly` för alla källor, även STAC (beslut 3).

### Steg 3: Schema och blågrön uppdatering

1. **CronJob `des-chatbot-indexer`** i `prithvi-training-default`:
   - körs varje vecka, söndag 03:00;
   - bara CPU, med små resurser;
   - `concurrencyPolicy: Forbid`, `activeDeadlineSeconds`, `backoffLimit: 1`.
2. **Varje körning bygger en ny samling**, `des_knowledge_<datum>`. Den valideras enligt steg 4, och sedan flyttas Qdrant-aliaset `des_knowledge_live` till den. Den föregående samlingen behålls för återställning; äldre än två versioner tas bort.
3. **En engångsändring i `rag-api`:** `COLLECTION_NAME=des_knowledge_live`. Ett alias kan inte heta samma sak som den befintliga samlingen `des_knowledge`.
4. **Samma embedding-modell** som i dag (384 dimensioner, flerspråkig). Byte av modell kräver en medveten fullständig omindexering (README, `des-contracts`) och ingår inte här.

### Steg 4: Validering före växling

Aliaset flyttas bara om allt nedan går igenom.

1. **Lägsta antal punkter per källtyp,** till exempel WordPress, community och ImintEngine var för sig. Tröskelvärdena sätts efter första lyckade körningen.
2. **En frågelista med 10–15 frågor och förväntad källa bland de fem bästa träffarna.** Två exempel:
   - "Vad är IMINT Engine?" → ImintEngines README.
   - "Hur laddar jag en datakub med openEO på DES?" → en tutorial i community-repot.
3. **Röktest av `/api/chat`** efter växlingen.
4. **Körloggen** visar antal punkter per källa och resultatet av frågelistan.

### Steg 5: Märkning i svaren

När ett svar bygger på en källa med `status: experimental` lägger `rag.py` till att det rör sig om experimentell kod och demonstrationer, inte validerade produkter. Det är samma hållning som SDL:s slutrapport har.

## Städning

`imint-engine` och `des-chatbot` i Qdrant används inte av chatboten. Föreslaget: ta bort dem när det är bekräftat att ingen annan tjänst läser dem.

## Ingår inte

- Byte av embedding-modell.
- Ändringar i Neo4j eller kunskapsgrafen.
- Ändringar i vLLM eller Mistral.
- Ändringar i widgeten eller WordPress.

## Risker

- **Publik chatbot och experimentellt material.** Hanteras med källurvalet i steg 2 och märkningen i steg 5.
- **Produktionsmiljön.** Indexeringen kräver ingen GPU och rör inte `vllm-mistral`. Med blågrön växling ser användarna aldrig ett halvbyggt index.
- **Flytten av ImintEngine ändrar URL:er.** Källorna styrs av konfigurationen, så det räcker att ändra en rad.
- **Okänt ursprung för publikationerna.** Steg 0 blockerar: inget nytt index byggs förrän skriptet är hittat.

## Beslut (Tobias Edman, 7 december 2026)

0. Planen publiceras i det här repot i sin nuvarande form.
1. Publikationerna byggs om från sin källa; första nya indexet väntar tills skriptet är hittat (steg 0).
2. Källorna enligt steg 2: webbplatsen, STAC, community-repot och ImintEngines dokumentation nu, ImintEngine märkt experimentell. Fall-notebooks först när de är sammanslagna och publicerade.
3. Veckovis ombyggnad av alla källor, natten mot söndag.
4. Blågrön växling via Qdrant-alias, med engångsändringen av `COLLECTION_NAME` i `rag-api`.
5. Kodsamlingarna `imint-engine` och `des-chatbot` tas bort efter kontroll av att ingen annan tjänst läser dem, och efter en snapshot.
6. Claude bygger steg 1, 2 och 4 i repot via granskade PR:er. CronJob, alias och `rag-api`-ändringen driftsätts steg för steg med Tobias klartecken före varje steg, när få använder tjänsten.

## Ordning

1. **Spåra ursprunget (blockerar):** steg 0.
2. **I repot, testbart lokalt:** steg 1 och testerna, steg 4:s frågelista.
3. **Konfiguration:** källorna i steg 2.
4. **Driftsättning, ett steg i taget efter klartecken:** CronJob, alias och `rag-api`-ändringen (steg 3), märkningen (steg 5) och städningen.
