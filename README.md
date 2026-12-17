# Model Vault

A small self-hosted web app for downloading and keeping your own copies of AI models from [Hugging Face](https://huggingface.co).

Paste in a model name or link, choose the files you want, and Model Vault downloads them to your NAS or server. It then keeps a searchable catalogue of everything you've stored. It stores models; it doesn't run them.

![Model Vault showing the download queue](docs/overview.png)

> [!WARNING]
> **Model Vault has no login.** Anyone who can open the page can start downloads, change settings and delete models. Run it on a trusted home network or behind a private VPN. Never expose it to the internet.

## Features

**Add models**
- Paste repo names, Hugging Face links, or `hf download` / `huggingface-cli download` commands, up to 40 lines at a time
- See the size, format, licence and access requirements before downloading
- Pick a single GGUF quantisation instead of downloading every version
- Include or exclude files with patterns such as `*.safetensors`
- Datasets and Spaces work too

**Download**
- Queue with pause, resume, cancel, retry and move up
- Carries on from where it stopped after a pause, dropped connection or restart, even partway through a large file
- Checks the SHA-256 of any file it continues before accepting it
- Up to 5 automatic attempts on temporary errors
- Optional download hours, for example overnight only
- Free-space reserve, so downloads don't quietly fill the disk

**Look after your library**
- Search, filter, sort and add notes
- Check that files are present and the right size
- Check for updates, and repair or re-download
- Models you copy in by hand appear as well

## Screenshots

### Choosing what to download

![Looking up a model and choosing a quantisation](docs/add-model.png)

### The library

![The library with one model's details open](docs/library.png)

### Settings

![The settings panel](docs/settings.png)

### On a phone

<img src="docs/mobile.png" alt="Model Vault on a phone" width="320">

## Quick start

You need a Linux machine with Docker and Docker Compose, and plenty of disk space. Large models can be hundreds of gigabytes each.

**1. Get the code**

```bash
git clone https://github.com/IamGPIO/model-vault.git
cd model-vault
```

**2. Create a storage folder** that your user can write to:

```bash
sudo mkdir -p /srv/ai-models
sudo chown "$(id -u):$(id -g)" /srv/ai-models
```

**3. Create your settings file**, then edit it to suit:

```bash
cp .env.example .env
```

| Setting | What it does | Default |
|---|---|---|
| `VAULT_STORAGE` | Folder where models are stored (required) | `/srv/ai-models` in the example |
| `VAULT_PORT` | Port for the web page | `3010` |
| `PUID` / `PGID` | User and group that own the storage folder; run `id` to find yours | `1000` |
| `VAULT_SHARE_PREFIX` | Optional network path to the same folder, shown in the web page | empty |

**4. Start it**

```bash
docker compose up -d --build
```

**5. Open** `http://<your-server>:3010`

**6. Set "Keep free" in Settings.** It starts at 1,000 GB, so on a smaller disk every download will show a warning until you lower it.

### Gated models

Some models, such as Llama and Gemma, require you to accept terms first:

1. Open the model's page on Hugging Face and accept its terms.
2. Create a **Read** token at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens).
3. Save it in Model Vault's Settings.

The token is stored as plain text in `.vault/settings.json` inside your storage folder. If you share that folder on your network, other people may be able to read it.

## Everyday commands

| Task | Command |
|---|---|
| View the log | `docker compose logs -f` |
| Restart, or apply a change to the Python code | `docker compose restart` |
| Apply a change to `.env` | `docker compose up -d` |
| Update to the latest version | `git pull && docker compose up -d --build && docker compose restart` |
| Stop | `docker compose down` |

Each download also has its own log in `.vault/logs/` inside the storage folder.

## How it works

```
Browser ──► web app (main.py) ──► download process (fetch.py) ──► Hugging Face
                  │                          │
                  └─────► storage folder ◄───┘
```

| File | Purpose |
|---|---|
| `app/main.py` | Web server, download queue, catalogue and API |
| `app/fetch.py` | Downloads one model, then exits |
| `app/resumable.py` | Lets interrupted files continue instead of starting again |
| `app/static/index.html` | The whole web page, with no build step |

- Built with Python, FastAPI and the official `huggingface_hub` library.
- Each download runs as its own process and is tied to one exact version of the model, so files can't change partway through.
- There is no database. Queue, settings and model details are JSON files in the storage folder.

```
<storage folder>/
├── <org>/<model>/            one folder per model
│   └── .vault.json           source, version, licence, file list, notes
├── _datasets/<org>/<name>/
├── _spaces/<org>/<name>/
└── .vault/                   queue, settings, logs and cache
```

Models are ordinary files in ordinary folders, so you can still use them without Model Vault.

## API

Interactive documentation is at `/docs` on your own server.

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/status` | Disk space, settings and current download |
| POST | `/api/settings` | Change settings or the token |
| POST | `/api/preview` | Look up models without downloading |
| GET | `/api/jobs` | List the queue |
| POST | `/api/jobs` | Add a download |
| POST | `/api/jobs/{id}/{action}` | `pause`, `resume`, `retry`, `cancel`, `remove` or `up` |
| POST | `/api/jobs/clear-finished` | Clear finished downloads from the list |
| GET | `/api/library` | List stored models |
| GET | `/api/library/files?path=` | List a model's files |
| POST | `/api/library/notes` | Save notes |
| POST | `/api/library/verify` | Check files are present and the right size |
| POST | `/api/library/check` | Check for updates |
| POST | `/api/library/redownload` | Repair or update a model |
| POST | `/api/library/delete` | Permanently delete a model |

For example, to queue one version of a model:

```bash
curl -X POST http://localhost:3010/api/jobs \
  -H "Content-Type: application/json" \
  -d '{"repo_id": "unsloth/Qwen3-8B-GGUF", "include": ["*Q4_K_M.gguf"]}'
```

## Known limitations

- Continuing part-files relies on an internal function in `huggingface_hub`, so that version is pinned. With an incompatible version, downloads still work but interrupted files start again.
- Verify and update checks compare file sizes, not contents. They can miss corruption or changes that leave the size the same.
- Update checks don't report new files added to the original.
- Updates and repairs use the `main` branch, even if you first downloaded a different one.
- Each restart after a download-hours pause counts as an attempt. A download spread over several nights may stop at its next connection error; Retry resumes it.
- FastAPI and Uvicorn aren't fully pinned, so a rebuild may bring in newer versions.
- There are no automated tests.
- The page loads its fonts from Google Fonts.

## Contributing

Issues and pull requests are welcome. The limitations above are good places to start.

## Licence

The code is released under the [MIT licence](LICENSE). Models you download have their own licences, so check those before using them.

Model Vault is an independent project and isn't affiliated with Hugging Face.
