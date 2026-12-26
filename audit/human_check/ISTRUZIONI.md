# Controllo umano dell'audit: istruzioni per gli annotatori

## Cosa c'è in questa cartella

| file | per chi |
|---|---|
| `annotatore_A.xlsx` (o `.csv`) | primo annotatore |
| `annotatore_B.xlsx` (o `.csv`) | secondo annotatore |
| `chiave_NON_APRIRE.csv` | **non aprire** prima di aver finito: contiene la regola e il verdetto degli agenti |
| `ISTRUZIONI.md` | questo file |

I due fogli contengono gli stessi 72 casi. Ognuno di voi compila **solo il proprio foglio**, da solo. Non confrontate i giudizi prima di aver finito: l'accordo tra voi due è una delle misure del paper.

## Cosa giudicare

Ogni riga è un valore di **paese** (`attribute = country`, codice ISO a due lettere, per esempio `US`, `IT`) oppure di **settore** (`attribute = sector`). Il dataset ha **dedotto** questo valore: nessun tracker lo riportava. La domanda è: **il valore in `value` è corretto per questa vittima?**

- **Paese:** il paese della **sede principale** dell'organizzazione. Per una filiale con un sito proprio (per esempio `acme.de`), il paese della filiale.
- **Settore:** l'attività principale, cioè una delle 13 classi qui sotto.

| classe | include |
|---|---|
| Professional Services | studi legali e contabili, consulenza, ingegneria, architettura, immobiliare, agenzie per il lavoro |
| Manufacturing | industria, costruzioni, materiali da costruzione |
| Technology | software, servizi IT, telecomunicazioni |
| Healthcare | ospedali, cliniche, studi medici, farmaceutica |
| Retail & E-Commerce | commercio al dettaglio e all'ingrosso, e-commerce |
| Financial Services | banche, assicurazioni, investimenti |
| Transportation | logistica, trasporti, spedizioni, automotive |
| Education | scuole, università, formazione |
| Government & Defense | enti pubblici, comuni, forze armate |
| Agriculture and Food Production | agricoltura, alimentare, bevande |
| Energy & Utilities | energia, acqua, gas, rifiuti |
| Hospitality | hotel, ristoranti, turismo, viaggi |
| Other | non profit, enti religiosi, media, sport, altro |

## Come verificare

**Fonti ammesse:** il sito ufficiale della vittima (anche su archive.org), i registri delle imprese, LinkedIn, Wikipedia, le notizie.

**Fonti vietate:**
- i tracker ransomware: ransomware.live, Ransomfeed, RansomLook, ransomwatch, Hackmanac, FalconFeeds e simili, perché sono le fonti stesse del dataset;
- qualsiasi LLM o chatbot (ChatGPT, Claude, Gemini, Copilot, la risposta AI dei motori di ricerca), perché il controllo deve essere indipendente dagli agenti.

## Cosa scrivere

| colonna | contenuto |
|---|---|
| `label` | `correct`, `wrong` oppure `unsure` (nell'xlsx c'è un menu a tendina) |
| `correct_value` | solo se `wrong`: il valore giusto (codice ISO o classe di settore) |
| `evidence_url` | il link che ha deciso il giudizio |
| `note` | facoltativa |

Usate `unsure` quando l'organizzazione non è identificabile o quando il settore sta a cavallo di due classi. Non cambiate le altre colonne e non riordinate le righe.

Tempo stimato: circa 1,5–2,5 ore per annotatore (1–2 minuti per caso).

## Dopo

1. Ognuno restituisce il proprio foglio compilato. Rimettete i file in questa cartella con lo stesso nome.
2. Lanciate `python3 evaluate_human_check.py` dalla cartella `pipeline2026`. Lo script elenca i casi in cui non siete d'accordo.
3. Discutete solo quei casi e scrivete il giudizio comune in `consenso.csv`, con le colonne `case,label`.
4. Rilanciate lo script. Il risultato va in `report.json`: accordo tra annotatori (% e κ), accordo umani–agenti (% e κ) e precisione con intervallo di Wilson al 95%.
