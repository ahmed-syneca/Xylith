# Syneca Image Search: demo script, flow and integration

For: the live demo to the Syneca team and prospects. About 12 minutes, plus questions.

---

## 1. The one-line pitch

> Companies already own millions of images (product shots, scanned forms, site and branch photos, engineering drawings) that nobody can find. Syneca Image Search makes every one of them findable by **what it shows, the numbers printed on it and the date it was made**. It runs on the customer's own servers, on CPU, with no AI usage fees, and it records where every fact came from.

How it fits Syneca: Syneca already **archives** enterprise data and lets people **retrieve** it in plain English. Images are the part of the archive that is hardest to search. This is the visual layer of Syneca Archive and Retrieve.

---

## 2. Before the demo (do this 15 minutes early)

1. Start the backend (`backend/`, port 8000) and the frontend (`frontend/`, port 5173). Open **Image search**.
2. Click **Analyse a folder**, choose `~/Downloads/fashion-demo`, name it `Fashion demo`, start. **It takes about 6½ minutes** for 2,000 images. Let it finish.
3. Type your name in **Curate › Your name**, so the history shows who made changes.
4. Keep `~/Downloads/fashion-demo/product-master.csv` ready for step 6 of the script.
5. Have a second, empty folder ready if you want to show analysis starting live (any small folder of images).

What is in the demo folder: 2,000 product photos laid out like a real brand archive.

| Folder | Images | File names |
|---|---|---|
| `Catalogue shoots/<category>/<sub-category>` | 1,005 | descriptive, e.g. `Nike Men Black Running Shoes_37210.jpg` |
| `Campaigns/<year> <season>` | 615 | mixed descriptive and `IMG_…` |
| `Unsorted camera uploads/<year-month>` | 380 | only camera names, e.g. `DSC_37309.jpg` |

File dates follow each product's season, 2010 to 2019.

---

## 3. The flow (what happens under the hood)

```
 Folder / archive source
        │
        ▼
 1. ANALYSE (once per image, CPU)
    checksum · metadata (EXIF/IPTC/XMP) · every date found · text in the image (OCR)
    numbers and part/SKU codes · measured colours · image fingerprint · near-duplicate hash
        │
        ▼
 2. LEARN (per collection, about 20 seconds for 2,000 images)
    the collection's own vocabulary (from names, folders, printed text)
    which words the pictures confirm · tags shared between look-alike images
    visual groups and their names · search weights tuned to this collection
        │
        ▼
 3. KNOWLEDGE (facts with provenance)
    years · folders · what it shows · colours · recurring numbers · number patterns
    camera · creator · place · and any kind people or catalogues add
    every fact says where it came from and how sure the system is
        │
        ▼
 4. SEARCH                                   5. CURATE (people)
    words, numbers, dates, colours            review what the system inferred, one by one
    and pictures, fused into one ranking       add / confirm / remove facts in bulk
    filters with counts · value pages          import catalogues (CSV product or part registers)
        ▲                                      hide junk · rename kinds · audit log with undo
        └──────────── corrections feed back into learning ◄────┘
```

Three properties to say out loud:

1. **Nothing is lost.** The originals are never copied or changed. Every image keeps its checksum (there is a *Verify checksum* button), and every fact keeps its source.
2. **No AI usage fees.** A small image model and OCR run on an ordinary CPU, with no language model and no per-image API cost. That matters at 20 TB.
3. **It learns each archive's own language.** Nothing is hard-coded for fashion. The same pipeline handles engineering drawings and animal photos (both tested).

---

## 4. The script

### Step 1: The problem (1 min)

**Show:** the Image search page, the sky header with prints from the collection.

**Say:** "This is a fashion brand's archive: 2,000 photos. Half are filed neatly, some are in campaign folders, and 380 came straight off a camera, called `DSC_37309` and nothing else. That's what real archives look like. In most companies, nobody can find those 380."

### Step 2: Analyse a folder (1 min)

**Show:** **Analyse a folder**, browse to a folder, start. Show the progress for a few seconds, then switch to the `Fashion demo` collection you analysed earlier.

**Say:** "You point it at a folder, a share or an archive export. It reads every image once: dates, metadata, text printed on the image, colours, a fingerprint of the picture. 2,000 images took six and a half minutes on this laptop, with no cloud and no GPU."

### Step 3: Search by what it shows (2 min)

Type these, one at a time:

| Search | What to point out |
|---|---|
| `kurtas` | 10 of 10 right |
| `sneakers` | no file is called "sneakers": it found them from the pictures |
| `watches` | scroll: camera-named files like `IMG_32301.jpg` show up, found from the picture alone |
| `red t-shirts` | colour is measured from the pixels, not guessed from the name |
| `women heels` | gender plus product type |

**Say:** "Under each result it tells you *why* it matched: the words, the picture, a learned tag, the colour. Nothing is a black box."

Avoid on stage: `black handbags` and `white sports shoes` are the weakest searches (6 and 7 of 10).

### Step 4: Search by number (1 min)

**Type:** `37309`

**Say:** "In banking, engineering and retail, people search by number: an account, a part, a SKU. The exact match comes first, even when the number is the only thing in the file name."

### Step 5: Filters and value pages (2 min)

**Show:** the sidebar filters, with counts. Tick a **Year**, then a colour. Open a value's page with the ↗ arrow, e.g. a brand or a recurring number.

**Say:** "Every filter is built from the archive itself, not configured by hand. Each value has its own page: where the fact came from, how it spreads over time, what it appears with."

### Step 6: Connect to the business record (2 min). This is the strongest moment.

**Show:** **Curate › Catalogues**, upload `product-master.csv`. Show the preview: it detects the `id` column and that about 1,994 values appear on images. Import.

**Then:** go back and search `IMG_` or open a camera-named file → **Facts** tab.

**Say:** "This is a product register exported from the ERP. The system matched it to the images by product number, including the files that only had a camera name. Those 380 'lost' photos now carry brand, category, colour and season, and the whole row is searchable. In Syneca terms: the image archive is now joined to the structured archive."

### Step 7: People stay in control (2 min)

**Show:** **Curate › To review** → **One by one**. Answer two with **Y** and **N**. Then **History**: point at the names, times and **Undo**. Then the **Hide** button on a junk value.

**Say:** "The system shows what it is unsure about, least certain first. A person confirms or rejects, and the system learns from it. Every change is recorded with who and when, can be undone, and never touches the original. That is the audit trail compliance teams ask for."

### Step 8: Close (1 min)

**Say:** "So: find any image by what it shows, the numbers on it and its date. Link images to the business records they belong to. Keep a full audit trail. All on your own servers, with no per-image AI cost. Inside Syneca, this becomes the visual side of Archive and Retrieve."

---

## 5. How it integrates with Syneca

Syneca describes itself as an *Enterprise Archival Intelligence Platform* with four capabilities (**Archive, Retrieve, Comply, Govern**), SIA for plain-English questions, 50+ connectors, open Parquet on S3-compatible storage, and on-prem, cloud or hybrid deployment. Here is where Image Search plugs in.

| Syneca capability | Image Search's part | Status |
|---|---|---|
| **Archive** (connectors: SharePoint, Google Drive, Office 365, file shares…) | Syneca's connectors deliver images. Image Search analyses each one once and keeps a record per image (checksum, dates, text, numbers, colours, fingerprint). | Analysis: **built**. Today it reads local and network folders. Reading from Syneca's connectors: **to build** |
| **Archive** storage (open Parquet on S3) | Export each image's record and facts as Parquet next to the archive, so they live in the same open format | **To build** (records are JSON in SQLite today) |
| **Retrieve** (search, SQL Workbench / Trino) | A search API: words, numbers, dates, colours and pictures, with filters. Facts as a table for SQL queries ("all images of part X in 2023") | Search API: **built** (`/api/retrieval`). SQL/Trino view: **to build** |
| **SIA** (plain-English questions) | SIA calls Image Search as a tool: "show approved photos of product 37309 from summer 2016" → SIA turns it into a search, and Image Search returns images with their sources | **To build** (the API exists. It needs the tool definition and access control) |
| **Comply** | Originals never altered · checksum verification · source and confidence on every fact · full audit log with undo | **Built** |
| **Govern** | Who can see which collection · retention and legal hold on images · flags for personal data (faces, ID documents) | **To build** |

### Proposed technical flow inside Syneca

```
 Syneca connectors ──► image files land in the archive (S3 / share)
                              │
                              ▼
                 Image Search analysis worker  (CPU, on the customer's servers)
                              │  per image: record + facts + image fingerprint
                              ▼
        ┌──────────── Syneca archive (Parquet on S3) ────────────┐
        │  image records · facts with provenance · audit log      │
        └─────────────────────────────────────────────────────────┘
                 │                         │                      │
                 ▼                         ▼                      ▼
        Syneca Retrieve UI          SIA (tool call)        SQL Workbench / Trino
        (this search page)          plain-English Q&A      reports and joins with ERP data
```

### What we would build to integrate (in order)

1. **Access control.** Single sign-on and per-collection permissions, using Syneca's identities. Nothing ships to a bank without this.
2. **Connectors.** Read images from Syneca's archive storage and connectors instead of a local folder, and re-check only new or changed files.
3. **Scale.** Replace the in-memory image index with a vector store that handles millions of images. Syneca already supports "bring your own vector store".
4. **Parquet export and a SQL view**, so image facts can be joined with structured archive data in Trino.
5. **SIA tool.** Expose search as a tool SIA can call, returning images with their sources.
6. **Governance.** Retention and legal hold for images, plus flags for personal data.

---

## 6. Honest answers to likely questions

**"How accurate is it?"**
On our test sets, the first useful result comes back in the top 1 or 2 most of the time:
- fashion: nDCG@10 0.77, MRR 0.85
- engineering drawings: nDCG@10 0.83, MRR 0.98

On this demo folder, 9 of the 10 searches above had 9 or 10 right in the top 10. For a customer, we would run a pilot on their own archive and measure that.

**"Does it work on our documents (cheques, KYC forms, property photos)?"**
The pipeline is not fashion-specific. It reads printed text and numbers, and it learns each archive's own words. It has been tested on fashion, animals, posters and engineering drawings, **not yet on banking documents**. That is the first thing a pilot should test.

**"How big can it go?"**
Today it is comfortable at hundreds of thousands of images per collection. Millions need the vector-store step above.

**"Does it use ChatGPT or any cloud AI?"**
No. Analysis and search run locally on CPU. SIA's language models are optional and sit on top.

**"Can it change or lose our files?"**
No. It only reads the originals. Checksums let you verify any file at any time.

---

## 7. If something goes wrong on stage

- **A search looks weak:** use the filters instead, or open a value's page. Then say: "This is where a person's one-click correction teaches it."
- **Analysis is slow:** that's expected. It runs once per image, and you prepared the collection beforehand.
- **The sky header doesn't animate:** that's harmless. It falls back to a plain colour on machines without WebGL.
- **The backend is down:** restart it with `python -m uvicorn main:app --reload` in `backend/`.
