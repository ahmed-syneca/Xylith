# Syneca

Local-first image search and document reading. One FastAPI backend and one React/Vite frontend:

| Feature | What it does | Frontend | API |
|---|---|---|---|
| **Image search** | Indexes large image archives without losing any data, then searches them by content, text in the image, numbers, colour and date (for example "diwali 2025 red sarees" or "S-235"). Uses no LLMs and no fixed labels. | `http://localhost:5173/` | `/api/retrieval/…` |

## Requirements

- Python 3.12 and Node.js 18+.
- Tesseract 5, used by image search to read text in images (Ubuntu: `sudo apt install tesseract-ocr`).

## Start the backend

```bash
cd backend
python3 -m venv .venv            # skip if backend/.venv already exists
# CPU-only machines: install matching CPU builds of torch first
.venv/bin/python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -r requirements.txt
cp .env.example .env             # optional settings; the defaults work
.venv/bin/python -m uvicorn main:app --reload
```

On Windows use `.venv\Scripts\python.exe` in place of `.venv/bin/python`.

- The API runs at `http://127.0.0.1:8000`, with interactive docs at `/docs`.
- The first use downloads the small models it needs: Mirage, PaddleOCR, and GLiNER for document labels.

## Start the frontend

```bash
cd frontend
npm install
npm run dev
```

- Open `http://localhost:5173`. The dev server forwards `/api` to the backend.
- If the backend runs on another port, start the frontend with `API_URL=http://127.0.0.1:8010 npm run dev`.

## End-to-end flows

**Image search**
1. Open **Image search** and click **+ Analyse a folder**.
2. Browse to the folder, or paste its path, and click **Use this folder**. You'll see:
   - how many images it holds, including sub-folders
   - how many are new
   - an estimated time
3. Name the collection, choose how to read text inside images, and click **Analyse**.
   - A progress card shows images done, speed, time left and any files that could not be read.
   - The analysis runs on the server, so you can close the page.
   - **Stop** keeps what is finished; running it again continues where it stopped.
4. When it finishes, click **Open collection** and search. Try the example chips, or queries such as:
   - an event and year with a product: `diwali 2012 kurtas`
   - a colour with a product: `red sarees`
   - a part or drawing number, with or without the dash: `S-235` or `S235`
   - a product number: `40977`
5. Open a result to see:
   - every metadata field
   - the text read from the image, with boxes drawn on the picture
   - the original file's checksum, with a **Verify** button
   - similar images

**New images later:** click **↻ Check for new images** on the collection card. Only new or changed files are analysed.
**Which folders the screen can open:** by default `backend/data` and your home folder. Add drives or network shares with `RETRIEVAL_ALLOWED_ROOTS` in `backend/.env`.

**Image search from the command line** (scripts and scheduled jobs; run inside `backend/`):
```bash
.venv/bin/python -m retrieval data/retrieval/products.sqlite index /path/to/images
.venv/bin/python -m retrieval data/retrieval/products.sqlite learn
```
Collections made this way appear in the page automatically.
Details are in [backend/retrieval/README.md](backend/retrieval/README.md).

**Benchmarks** (from `backend/`):
```bash
.venv/bin/python ../benchmarks/prepare.py fashion data/kaggle/fashion-dataset/archive.zip data/bench/fashion
.venv/bin/python ../benchmarks/run.py data/bench/fashion
```
Collections under `data/bench/*/index.sqlite` show up automatically in the Image search page.

## Folders

```text
backend/main.py                    the FastAPI app
backend/retrieval/                 image search and documents: extract, read, label, store, learn, query, API
backend/services/vision_labeler.py Mirage, the small model that names objects and reads text
backend/data/                      runtime data, not in Git: collections, uploads, benchmark sets
benchmarks/                        benchmark set builder and evaluation runner
frontend/src/Root.jsx              top navigation
frontend/src/search/               image search UI
```
