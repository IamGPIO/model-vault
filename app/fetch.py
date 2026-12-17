"""
Download worker — runs as a separate process for each job so the web app can
pause/cancel it cleanly. Resumable: re-running with the same spec skips files
that are already complete and continues partial ones (see resumable.py).

Exit codes: 0 = done, 1 = temporary problem (will auto-retry), 2 = permanent
problem (needs the user: gated, not found, bad token, disk full).
Errors are printed as a single 'VAULT_ERROR: ...' line for the UI.
"""
import errno
import json
import os
import sys


# The Xet downloader can buffer several GB in memory by default, more than the
# container's mem_limit allows. Set these variables yourself to override the caps.
os.environ.setdefault("HF_XET_RECONSTRUCTION_DOWNLOAD_BUFFER_SIZE", "256000000")
os.environ.setdefault("HF_XET_RECONSTRUCTION_DOWNLOAD_BUFFER_PERFILE_SIZE", "64000000")
os.environ.setdefault("HF_XET_RECONSTRUCTION_DOWNLOAD_BUFFER_LIMIT", "768000000")


def fail(msg, code):
    print(f"VAULT_ERROR: {msg}", flush=True)
    sys.exit(code)


def main():
    spec = json.loads(sys.argv[1])
    from huggingface_hub import snapshot_download

    try:
        from huggingface_hub.errors import (GatedRepoError, HfHubHTTPError,
                                            RepositoryNotFoundError, RevisionNotFoundError)
    except ImportError:  # older huggingface_hub
        from huggingface_hub.utils import (GatedRepoError, HfHubHTTPError,
                                           RepositoryNotFoundError, RevisionNotFoundError)

    # fetch.py runs with -I, which leaves its own folder off the import path
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import resumable
    if not resumable.install():
        print("Note: this huggingface_hub version can't continue part-files, so they will start again.", flush=True)
    resumable.clear_unusable_parts(spec["local_dir"])

    print(f"Fetching {spec['repo_id']} @ {spec.get('revision')} include={spec.get('include')} "
          f"exclude={spec.get('exclude')} -> {spec['local_dir']}", flush=True)
    try:
        snapshot_download(
            repo_id=spec["repo_id"],
            repo_type=spec.get("repo_type") or "model",
            revision=spec.get("revision") or None,
            local_dir=spec["local_dir"],
            allow_patterns=spec.get("include") or None,
            ignore_patterns=spec.get("exclude") or None,
            max_workers=int(spec.get("max_workers") or 8),
            token=os.environ.get("HF_TOKEN") or None,
        )
    except GatedRepoError:
        fail("Gated model — open it on huggingface.co, click 'Agree and access', and save your token in Settings.", 2)
    except RepositoryNotFoundError:
        fail("Not found on Hugging Face (or it's private/gated and needs your token).", 2)
    except RevisionNotFoundError:
        fail("That revision no longer exists on Hugging Face — remove this download and add it again.", 2)
    except HfHubHTTPError as e:
        status = getattr(getattr(e, "response", None), "status_code", None)
        if status in (401, 403):
            fail("Hugging Face refused access — check your token in Settings and that you've accepted the model's terms.", 2)
        fail(f"Hugging Face error {status or ''}: {str(e).splitlines()[0]}", 1)
    except OSError as e:
        if e.errno == errno.ENOSPC:
            fail("The storage disk ran out of space.", 2)
        fail(f"{type(e).__name__}: {e}", 1)
    except Exception as e:
        fail(f"{type(e).__name__}: {str(e).splitlines()[0] if str(e) else ''}", 1)
    print("VAULT_DONE", flush=True)


if __name__ == "__main__":
    main()
