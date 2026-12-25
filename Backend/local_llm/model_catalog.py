"""Thread-safe catalog projection shared by the native model manager.

Text models come from the Hugging Face search and the llmfit catalog; image
models (MFLUX checkpoints) from image_models.py through the image service.
Every row carries its modality, runtime and capabilities, so the Models
screen can filter by what a model does rather than by where it comes from."""
from concurrent.futures import ThreadPoolExecutor
import threading
import time

from . import applog, hf, llmfit, models, phollama, runtimes, ui
from .config import favorites as load_favorites
from .config import note_release_dates, release_dates


class ModelCatalog:
    def __init__(self, cfg, download_manager=None, deleted=None, images=None):
        self.cfg = cfg
        self.images = images            # imaging.ImageService, or None
        self.image_mcp = None           # how agents reach it over MCP
        self.download_manager = download_manager
        self.deleted = deleted if deleted is not None else set()
        self.lock = threading.Lock()
        self._liked = None              # HF liked repos, cached for 5 min
        self._liked_at = 0.0
        self.ram_gb = ui.total_ram_gb()
        self.recommended = models.recommend_for_ram(self.ram_gb)
        self.lf = None

    def liked_set(self):
        """None without a token (rows then carry liked=null); failures keep
        the previous set — likes are decoration, never a catalog error."""
        token = self.cfg.hf_token
        if not token:
            return None
        if self._liked is None or time.time() - self._liked_at > 300:
            try:
                self._liked = hf.liked_models(token)
            except Exception as exc:  # noqa: BLE001
                applog.log.warning("HF liked repos failed: %s", exc)
                self._liked = self._liked or set()
            self._liked_at = time.time()
        return self._liked

    def refresh_likes(self):
        """The next catalog read refetches liked repos (the user just liked
        a model in the browser — the only place HF allows it)."""
        self._liked = None
        self._liked_at = 0.0

    def _annotate(self, rows):
        """User-owned facts beside the external benchmarks: HF like, local
        favorite and the fastest decode this machine actually measured."""
        liked = self.liked_set()
        speeds = hf.measured_speeds(self.cfg.home)
        favorites = load_favorites(self.cfg.home)
        for row in rows:
            row["liked"] = (row["id"] in liked) if liked is not None else None
            row["favorite"] = row["id"] in favorites
            row["measured_tps"] = speeds.get(row["id"])

    def _load_llmfit(self, refresh=False):
        if self.lf is None or refresh:
            loaded = llmfit.load(self.cfg.home, refresh=refresh)
            if loaded is not None:
                self.lf = loaded
        return self.lf

    def _row(self, rid, entry=None, downloads=0, likes=0, installed=None,
             gguf=False, released=None):
        # llmfit knows the release date offline; HF's createdAt covers repos
        # too fresh for that catalog (search results, GGUF pages).
        if not released and entry:
            released = str(entry.get("release_date") or "")[:10] or None
        size, size_bytes, downloading = "", 0, False
        if installed is not None:
            _rid, size, downloading = installed
            size_bytes = hf.model_disk_bytes(self.cfg.hf_hub, rid)
        if self.download_manager:
            downloading = downloading or self.download_manager.active(rid)
        downloads = downloads or (entry.get("hf_downloads") or 0 if entry else 0)
        likes = likes or (entry.get("hf_likes") or 0 if entry else 0)
        local_score, ram, total, active = models.score(self.ram_gb, rid, downloads)
        quant = models.disk_quant(rid)
        if quant:
            # a disk model takes as much memory as Phollama does not stream
            # — known once its header is on disk
            ram = (-(-hf.resident_bytes(self.cfg.hf_hub, rid) // 1024 ** 3)
                   if installed is not None else None)
        elif installed is not None:
            ram = models.ram_estimate_gb(rid, entry, size=size)
        elif ram is None and entry:
            ram = entry.get("recommended_ram_gb")
        reason = phollama.unavailable(self.cfg.phollama) if quant else None
        rating = llmfit.score(entry, self.ram_gb) if entry else None
        progress = (self.download_manager.progress(rid)
                    if self.download_manager else {})
        vision = bool(entry and ("vision" in rid.lower()
                                 or "vision" in str(entry.get("use_case", "")).lower()
                                 or entry.get("vision")))
        return {
            "id": rid,
            "modality": "text",
            "runtime": ("phollama" if quant
                        else "llama.cpp" if (gguf or "gguf" in rid.lower())
                        else "mlx-lm"),
            "capabilities": runtimes.capabilities(
                "mlx-lm", ["text_generation"] + (["vision_understanding"] if vision else [])),
            "installed": installed is not None,
            "size": size,
            "size_bytes": size_bytes,
            "downloading": downloading,
            "download_error": (self.download_manager.error(rid)
                               if self.download_manager else None),
            "download_bytes": progress.get("bytes", 0),
            "download_total": progress.get("total", 0),
            "download_rate": progress.get("rate", 0.0),
            "download_paused": progress.get("paused", False),
            "deleted_before": rid in self.deleted,
            "released_at": released,
            "downloaded_at": (hf.downloaded_at(self.cfg.hf_hub, rid)
                              if installed is not None or downloading else None),
            "downloads": int(downloads or 0),
            "likes": int(likes or 0),
            "score": round(rating["score"] if rating else local_score, 1),
            "rating": rating,
            "ram_gb": ram,
            "parameters_b": rating["params"] if rating else total,
            "active_parameters_b": active,
            "context": llmfit.ctx_str(entry) if entry else None,
            "tools": bool(entry and llmfit.has_tools(entry)),
            "gguf": gguf or "gguf" in rid.lower(),
            "recommended": rid == self.recommended,
            "helper": rid == self.cfg.small_model,
            "fits": None if ram is None else ram <= self.ram_gb,
            "disk": ({"quant": quant, "available": reason is None,
                      "reason": reason, "weights_bytes": size_bytes or None}
                     if quant else None),
        }

    def _refresh_metrics(self, rows, live_ids):
        """Refresh visible stale metrics and remote sizes; HF-page stats are live."""
        pending = {row["id"]: row for row in rows
                   if row["id"] not in live_ids
                   or (not row["installed"] and not row["size_bytes"])}
        if not pending:
            return

        def fetch(rid):
            try:
                return rid, hf.fetch_stats(rid, self.cfg.hf_token,
                                           quant=models.disk_quant(rid))
            except Exception:
                return rid, None

        with ThreadPoolExecutor(max_workers=8) as pool:
            results = pool.map(fetch, pending)
            for rid, stats in results:
                if stats is None:
                    continue
                row = pending[rid]
                row["downloads"] = stats["downloads"]
                row["likes"] = stats["likes"]
                if not row["installed"]:
                    row["size_bytes"] = stats["size_bytes"]
                    row["size"] = (ui.human_bytes(stats["size_bytes"])
                                   if stats["size_bytes"] else "")
                    if row["disk"]:
                        row["disk"]["weights_bytes"] = stats["size_bytes"] or None
                if row["rating"] is None:
                    score = models.score(self.ram_gb, rid, stats["downloads"])[0]
                    row["score"] = round(score, 1)

    def _downloaded(self, lf, query):
        installed = hf.scan_installed(self.cfg.hf_hub)
        dates = release_dates(self.cfg.home)
        rows = {row[0]: self._row(row[0], (lf or {}).get(row[0]), installed=row,
                                  released=dates.get(row[0]))
                for row in installed
                if not query or query.lower() in row[0].lower()}
        installed_ids = {row[0] for row in installed}
        active_ids = (self.download_manager.active_ids()
                      if self.download_manager else set())
        for rid in active_ids - rows.keys():
            if query and query.lower() not in rid.lower():
                continue
            row = self._row(rid, (lf or {}).get(rid), released=dates.get(rid))
            progress = self.download_manager.progress(rid)
            row["size_bytes"] = progress["bytes"]
            row["size"] = ui.human_bytes(progress["bytes"]) if progress["bytes"] else ""
            rows[rid] = row
        return list(rows.values()), installed_ids | active_ids

    def _image_rows(self) -> list:
        """Image checkpoints in the shape of a catalog row, with their own
        facts beside it (capabilities, licence, reference limit, …)."""
        if not self.images:
            return []
        try:
            catalog = self.images.catalog()
            self.image_mcp = catalog.get("mcp")
            rows = catalog["models"]
        except Exception as exc:  # noqa: BLE001 — the text catalog must not suffer
            applog.log.exception("image catalog failed: %s", exc)
            return []
        # the recommended checkpoint: the best rating among those that fit
        fitting = [r for r in rows if r["fits"] and "txt2img" in r["variants"]]
        best = max(fitting, key=lambda r: r["rating"]["score"])["id"] if fitting else None
        out = []
        for r in rows:
            dl = r.get("download") or {}
            rating = r["rating"]
            out.append({
                "id": r["id"], "modality": "image", "runtime": r["runtime"],
                "capabilities": r["capabilities"], "installed": r["downloaded"],
                "size": ui.human_bytes(r["size_bytes"]) if r["size_bytes"] else "",
                "size_bytes": r["size_bytes"],
                "downloading": bool(dl.get("active")), "download_error": dl.get("error"),
                "download_bytes": dl.get("bytes", 0), "download_total": dl.get("total", 0),
                "download_rate": dl.get("rate", 0.0), "download_paused": False,
                "download": dl,
                "downloads": 0, "likes": 0, "score": rating["score"], "rating": None,
                "image_rating": rating,
                "ram_gb": -(-r["min_ram_bytes"] // (1024 ** 3)),
                "parameters_b": r.get("params_b"), "active_parameters_b": None,
                "context": None, "tools": False, "gguf": False,
                "recommended": r["id"] == best, "helper": False, "fits": r["fits"],
                "deleted_before": False,
                "name": r["name"], "family": r["family"], "variants": r["variants"],
                "license": r["license"], "license_name": r["license_name"],
                "license_url": r["license_url"], "gated": r["gated"], "summary": r["summary"],
                "loaded": r["loaded"], "references": r["references"],
                "references_note": r["references_note"], "mask": r["mask"],
                "fp16": r["fp16"], "lora": r["lora"], "steps": r["steps"],
                "guidance": r["guidance"], "negative_prompt": r["negative_prompt"],
                "quantize_levels": r["quantize_levels"],
                "stored_quantize": r["stored_quantize"], "source": r["source"],
                "repo": r["repo"], "min_ram_bytes": r["min_ram_bytes"],
                "disk_bytes": r.get("disk_bytes", 0),
                "est_seconds": rating["est_seconds"],
                "measured": rating["measured"],
            })
        return out

    def list(self, scope="community", fmt="mlx", query="", sort="fit",
             offset=0, limit=50, refresh=False, local_only=False):
        if scope not in ("community", "all") or fmt not in ("mlx", "gguf"):
            raise ValueError("invalid catalog scope or format")
        if sort not in ("fit", "dl"):
            raise ValueError("invalid sort mode")
        offset = max(0, int(offset))
        limit = max(1, min(100, int(limit)))
        query = query.strip()

        if local_only:
            downloaded, _local_ids = self._downloaded(self.lf, query)
            downloaded.sort(key=lambda row: (-row["score"], row["id"]))
            self._annotate(downloaded)
            return {
                "ram_gb": self.ram_gb,
                "has_hf_token": bool(self.cfg.hf_token),
                "image_mcp": self.image_mcp,
                "gpu": ui.gpu_name(),
                "recommended": self.recommended,
                "small_model": self.cfg.small_model,
                "images": self._image_rows(),
                "downloaded": downloaded,
                "disk_models": [],
                "models": [],
                "has_more": False,
                "total": 0,
                "error": None,
            }

        with self.lock:
            lf = self._load_llmfit(refresh)
            downloaded, installed_ids = self._downloaded(lf, query)
            fetch_limit = offset + limit + len(installed_ids) + 1
            candidates = {}
            live_ids = set()
            error = None

            def add(rid, entry=None, downloads=0, likes=0, live=False, created=None):
                if rid in installed_ids:
                    return
                if live:
                    live_ids.add(rid)
                old = candidates.get(rid)
                candidates[rid] = (rid, entry or (old[1] if old else None),
                                   downloads or (old[2] if old else 0),
                                   likes or (old[3] if old else 0),
                                   created or (old[4] if old else None))

            if query:
                q = query.lower()
                if lf and fmt == "mlx":
                    for rid, entry in lf.items():
                        if q in rid.lower() and (scope == "all"
                                                 or rid.startswith(llmfit.PREFIX)):
                            add(rid, entry)
                try:
                    found = hf.fetch_page(0, fetch_limit, self.cfg.hf_token,
                                          scope, query, fmt)
                    if fmt == "mlx":
                        found += hf.fetch_page(0, fetch_limit, self.cfg.hf_token,
                                               scope, query, "gguf")
                    for item in found:
                        rid = item["id"]
                        add(rid, (lf or {}).get(rid), item["downloads"],
                            item["likes"], live=True, created=item.get("created_at"))
                    note_release_dates(self.cfg.home,
                                       {i["id"]: i.get("created_at") for i in found})
                except Exception as exc:
                    error = f"Hugging Face search failed: {exc}"
            elif fmt == "mlx" and lf:
                for rid, entry in lf.items():
                    if scope == "all" or rid.startswith(llmfit.PREFIX):
                        add(rid, entry)
            else:
                try:
                    page = hf.fetch_page(0, fetch_limit,
                                         self.cfg.hf_token, scope, fmt=fmt)
                    for item in page:
                        rid = item["id"]
                        add(rid, (lf or {}).get(rid) if fmt == "mlx" else None,
                            item["downloads"], item["likes"], live=True,
                            created=item.get("created_at"))
                    note_release_dates(self.cfg.home,
                                       {i["id"]: i.get("created_at") for i in page})
                except Exception as exc:
                    error = f"Hugging Face catalog failed: {exc}"
                    page = []

            # a disk model is offered by itself, wherever the search ranks it
            for rid in models.disk_models():
                if rid not in installed_ids and (not query
                                                 or query.lower() in rid.lower()):
                    add(rid, (lf or {}).get(rid), live=True)

            rows = [self._row(rid, entry, downloads, likes, gguf=fmt == "gguf",
                              released=created)
                    for rid, entry, downloads, likes, created in candidates.values()]
            disk = [row for row in rows if models.disk_quant(row["id"])]
            remote = [row for row in rows if not models.disk_quant(row["id"])]
            order = ((lambda row: (-row["downloads"], -row["score"],
                                   row["id"])) if sort == "dl" else
                     (lambda row: (-row["score"], -row["downloads"],
                                   row["id"])))
            remote.sort(key=order)
            total = len(remote)
            has_more = offset + limit < total
            remote = remote[offset:offset + limit]
            self._refresh_metrics(downloaded + remote + disk, live_ids)
            downloaded.sort(key=lambda row: (-row["score"], row["id"]))
            remote.sort(key=order)
            disk.sort(key=lambda row: row["id"])
            self._annotate(downloaded + remote + disk)
            return {
                "ram_gb": self.ram_gb,
                "has_hf_token": bool(self.cfg.hf_token),
                "image_mcp": self.image_mcp,
                "gpu": ui.gpu_name(),
                "recommended": self.recommended,
                "small_model": self.cfg.small_model,
                "images": self._image_rows(),
                "downloaded": downloaded,
                "disk_models": disk,
                "models": remote,
                "has_more": has_more,
                "total": total,
                "error": error,
            }
