"""Prepare pinned HUGSIM scenarios against a local simulator and its assets."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
import shutil
import tempfile
from typing import Callable
import urllib.request
import uuid
import zipfile

import yaml


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(Path(path).read_text())


def save_json(path, value):
    """Atomic replacement of this runner's own metadata, never simulator files."""
    path = Path(path)
    temporary = path.with_name(path.name + f".{uuid.uuid4().hex}.tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_once(path, content):
    """Never overwrite preparation inputs, including on a resumed prepare."""
    path = Path(path)
    if isinstance(content, str):
        content = content.encode()
    if path.exists():
        require(path.read_bytes() == content, f"Prepared input changed: {path}; use a NEW run directory")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        f.write(content)


def json_once(path, value):
    write_once(path, json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def difficulty(row):
    return row["mode"].split("_", 1)[0]


@dataclass(frozen=True)
class ScenarioSet:
    revision: str
    sha256: str
    datasets: dict[str, int]
    difficulties: dict[str, int]
    order_key: Callable

    @property
    def size(self):
        return sum(self.datasets.values())

    def archive(self, root, dest, requested):
        """Only the small, versioned YAML archive may be downloaded."""
        saved = dest / "scenarios.zip"
        assets = root / "HUGSIM_assets"
        url = f"https://huggingface.co/datasets/XDimLab/HUGSIM/resolve/{self.revision}/scenarios.zip"
        if requested is not None:
            source = requested.expanduser().resolve()
        elif saved.exists():
            source = saved
        else:
            named = assets / f"scenarios_{self.size}.zip"
            shared = assets / "scenarios.zip"
            source = named if named.is_file() else None
            if source is None and shared.is_file() and digest(shared) == self.sha256:
                source = shared

        if source is not None:
            with source.open("rb") as stream:
                content = stream.read(2_000_001)
        else:
            print(f"Downloading HUGSIM-{self.size} scenario YAMLs from {url}", flush=True)
            try:
                with urllib.request.urlopen(url, timeout=30) as response:
                    content = response.read(2_000_001)
            except OSError as exc:
                raise ValueError(f"Cannot download {url}. Pass a local copy with --scenarios-zip. {exc}") from exc
        require(hashlib.sha256(content).hexdigest() == self.sha256,
                f"HUGSIM-{self.size} scenario ZIP SHA-256 mismatch: {source or url}")
        write_once(saved, content)
        return saved

    def validate(self, rows):
        require(isinstance(rows, list) and len(rows) == self.size, f"Expected {self.size} scenarios")
        require(Counter(r["dataset"] for r in rows) == self.datasets, "Unexpected dataset counts")
        require(Counter(difficulty(r) for r in rows) == self.difficulties, "Unexpected difficulty counts")
        require(len({r["id"] for r in rows}) == self.size, "Duplicate scenario IDs")
        for row in rows:
            expected = f"{row['dataset']}/{component(row['scene'])}:{component(row['mode'])}"
            require(row["id"] == expected, f"Inconsistent scenario ID: {row['id']}")
        return rows

    def load_rows(self, dest):
        """Workers and summaries read the run's own manifest without fetching inputs."""
        path = dest / "manifest.json"
        plan = dest / "plan_inputs.json"
        if (dest / "preparation.json").is_file():
            require(digest(path) == read_json(plan)[str(path)], "Prepared manifest changed")
        return self.validate(read_json(path))

    def prepare(self, args):
        root, dest = args.data_root, args.run_dir
        prepared = dest / "prepared"
        marker = dest / "preparation.json"
        identity = {"split": self.size, "revision": self.revision, "sha256": self.sha256,
                    "data_root": str(root)}
        if marker.exists():
            require(read_json(marker) == identity, "Split or data root changed. Use a new run directory.")
        else:
            require(not any(p.name != ".runner.lock" for p in dest.iterdir()),
                    "Use a new empty run directory for this evaluation.")
        require(args.launcher.is_file(), f"Missing launcher: {args.launcher}")
        json_once(marker, identity)
        archive = self.archive(root, dest, args.scenarios_zip)
        rows = read_scenarios_archive(archive, self.datasets)
        rows.sort(key=self.order_key)
        self.validate(rows)
        sources = prepare_assets(root, prepared, rows, args.launcher)

        errors = []
        for row in rows:
            cfg = row.pop("config")
            filename = PurePosixPath(row["archive_member"]).name
            path = prepared / "configs/benchmark" / row["dataset"] / filename
            write_once(path, yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
            row.update(scenario_path=str(path), load_HD_map=bool(cfg.get("load_HD_map")),
                       scene_path=str(prepared / "scenes" / row["dataset"] / row["scene"]))
            source = sources[row["dataset"], row["scene"]]
            errors.extend(asset_errors(row, cfg, prepared, source))

        report = {"total": len(rows), "by_dataset": self.datasets, "by_difficulty": self.difficulties,
                  "asset_errors": errors, "ready_for_runtime_check": not errors}
        save_json(dest / "prepare_report.json", report)
        require(not errors, f"Missing HUGSIM assets. See {dest / 'prepare_report.json'} and retry.")
        manifest = dest / "manifest.json"
        json_once(manifest, rows)
        paths = {manifest, marker, archive, *prepared.joinpath("configs").rglob("*.yaml")}
        plan = dest / "plan_inputs.json"
        json_once(plan, {str(p): digest(p) for p in sorted(paths)})
        return rows, prepared, {Path(__file__).resolve(), plan, *paths}


# Keep the original order of each benchmark for round-robin GPU assignments.
SCENARIO_SETS = {
    "436": ScenarioSet(
        revision="38433e301bef99dca09f7bbd10f3145449fb66a2",
        sha256="51cfa594a1d6ab038db23ff24ba071f42bb706f0d63289df95b437a18811486b",
        datasets={"kitti360": 113, "nuscenes": 88, "pandaset": 127, "waymo": 108},
        difficulties={"easy": 80, "medium": 157, "hard": 96, "extreme": 103},
        order_key=lambda row: (row["dataset"], row["archive_member"]),
    ),
    "345": ScenarioSet(
        revision="fb8ecd45b6d9377b70c59c2b03804b00a1259cb5",
        sha256="e0e4779375f37bb0757a44a3ea06386c193455a889a437e7d198826fbd1dede8",
        datasets={"kitti360": 79, "nuscenes": 87, "pandaset": 51, "waymo": 128},
        difficulties={"easy": 49, "medium": 126, "hard": 86, "extreme": 84},
        order_key=lambda row: row["id"],
    ),
}


def component(value):
    require(isinstance(value, str) and value not in (".", "..")
            and re.fullmatch(r"[A-Za-z0-9_.-]+", value), f"Unsafe identifier: {value!r}")
    return value


def scenario_config(text, label):
    """Keep string IDs and actor motion parameters intact when resolving vehicle paths."""
    cfg = yaml.safe_load(text)
    strings = yaml.load(text, Loader=yaml.BaseLoader)
    require(isinstance(cfg, dict) and isinstance(strings, dict), f"Not a scenario: {label}")
    for key in ("scene_name", "mode"):
        cfg[key] = component(strings[key])
    require(re.fullmatch(r"(easy|medium|hard|extreme)_\d+", cfg["mode"]), f"Bad mode: {label}")
    require(isinstance(cfg["plan_list"], list), f"Bad plan_list: {label}")
    for i, actor in enumerate(cfg["plan_list"]):
        require(isinstance(actor, list) and len(actor) == 8, f"Bad actor {i}: {label}")
        asset = strings["plan_list"][i][5].replace("\\", "/")
        suffix = "/postprocess/shadow.pth"
        if asset.endswith(suffix):
            asset = asset[:-len(suffix)]
        actor[5] = component(PurePosixPath(asset).name)
        if actor[6] == "UnicyclePlanner":
            actor[7]["uc_id"] = component(strings["plan_list"][i][7]["uc_id"])
    if cfg.get("start_velo") == "1R":
        require(cfg["scene_name"] == "140045460035_0_200" and cfg["mode"] == "hard_00"
                and "waymo" in label, f"Unexpected start_velo typo: {label}")
        cfg["start_velo"] = 1
    require(type(cfg.get("start_velo")) in (int, float)
            and math.isfinite(cfg["start_velo"]), f"Invalid start_velo: {label}")
    return cfg


def read_scenarios_archive(path, datasets):
    rows = []
    with zipfile.ZipFile(path) as archive:
        require(sum(i.file_size for i in archive.infolist()) < 20_000_000, "Unexpected scenario archive size")
        for info in archive.infolist():
            rel = PurePosixPath(info.filename)
            if info.is_dir() or rel.suffix not in (".yaml", ".yml"):
                continue
            if "__MACOSX" in rel.parts or rel.name.startswith("._"):
                continue
            require(not rel.is_absolute() and ".." not in rel.parts, f"Unsafe ZIP member: {rel}")
            matches = [d for d in datasets if d in rel.parts[:-1]]
            require(len(matches) == 1, f"Unknown dataset: {rel}")
            ds = matches[0]
            cfg = scenario_config(archive.read(info).decode("utf-8-sig"), str(rel))
            sid = f"{ds}/{cfg['scene_name']}:{cfg['mode']}"
            rows.append({"id": sid, "dataset": ds, "scene": cfg["scene_name"],
                         "mode": cfg["mode"], "archive_member": str(rel), "config": cfg})
    return rows


def ensure_link(source, target):
    source = Path(source).resolve()
    if target.exists() or target.is_symlink():
        require(target.is_symlink() and target.resolve() == source, f"Occupied link target: {target}")
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.symlink_to(source, target_is_directory=source.is_dir())


def install_scene_zip(archive, target):
    """Extract a local scene archive into this run without following archive links."""
    with zipfile.ZipFile(archive) as z:
        roots = [PurePosixPath(i.filename).parent for i in z.infolist()
                 if PurePosixPath(i.filename).name == "scene.pth" and "__MACOSX" not in i.filename]
        require(len(roots) == 1, f"Expected one scene root: {archive}")
        prefix = roots[0]
        for info in z.infolist():
            rel = PurePosixPath(info.filename)
            require(not rel.is_absolute() and ".." not in rel.parts, f"Unsafe ZIP path: {rel}")
            require((info.external_attr >> 16) & 0o170000 != 0o120000, f"ZIP symlink: {rel}")
            if not rel.is_relative_to(prefix) or info.is_dir() or "__MACOSX" in rel.parts:
                continue
            tail = rel.relative_to(prefix)
            if tail.name.startswith("._"):
                continue
            dest = target / str(tail)
            require(not dest.is_symlink() and dest.resolve().is_relative_to(target), f"Unsafe scene path: {dest}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            if tail == PurePosixPath("cfg.yaml"):
                write_scene_config(yaml.safe_load(z.read(info)), target)
            elif dest.exists():
                require(dest.stat().st_size == info.file_size, f"Incomplete scene asset: {dest}")
            else:
                with tempfile.TemporaryDirectory(dir=dest.parent) as staging:
                    temporary = Path(staging) / "asset"
                    with z.open(info) as src, temporary.open("xb") as dst:
                        shutil.copyfileobj(src, dst)
                    temporary.replace(dest)


def write_scene_config(cfg, target):
    require(isinstance(cfg, dict) and not {"scenario", "base", "camera", "kinematic"}.intersection(cfg),
            f"Invalid scene config or conflicting runtime sections: {target}")
    cfg["model_path"] = str(target)
    write_once(target / "cfg.yaml", yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))


def prepare_assets(root, prepared, rows, launcher):
    """Reference shared assets without rewriting the simulator or its source files."""
    assets = root / "HUGSIM_assets"
    cars = assets / "3DRealCar"
    cache = assets / "nusc_map_cache"
    require(cars.is_dir(), f"Missing local HUGSIM vehicle assets: {cars}")
    require(cache.is_dir(), f"Missing local HUGSIM map cache: {cache}")
    ensure_link(cars, prepared / "3DRealCar")
    ensure_link(cache, prepared / "nusc_map_cache")

    for ds in sorted({r["dataset"] for r in rows}):
        path = root / "HUGSIM/configs/sim" / f"{ds}_base.yaml"
        cfg = yaml.safe_load(path.read_text())
        require(isinstance(cfg, dict), f"Invalid HUGSIM base config: {path}")
        cfg.update(model_base=str(prepared / "scenes" / ds), realcar_path=str(prepared / "3DRealCar"),
                   ltf_path=str(launcher), output_dir=str(prepared / "unused_output_prefix_"))
        if isinstance(cfg.get("HD_map"), dict):
            cfg["HD_map"]["path"] = "__CACHE_ONLY_NO_RAW_DATA__"
        write_once(prepared / "configs/sim" / path.name, yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))

    sources = {}
    for ds, scene in sorted({(r["dataset"], r["scene"]) for r in rows}):
        relative = Path("scenes") / ds / scene
        target = prepared / relative
        source = assets / relative
        if source.is_dir():
            for item in source.iterdir():
                if item.name != "cfg.yaml":
                    ensure_link(item, target / item.name)
            if (source / "cfg.yaml").is_file():
                write_scene_config(yaml.safe_load((source / "cfg.yaml").read_text()), target)
        elif (archive := source.with_name(scene + ".zip")).is_file():
            install_scene_zip(archive, target)
            source = target
        sources[ds, scene] = source
    return sources


def asset_errors(row, cfg, prepared, scene):
    cars = (prepared / "3DRealCar").resolve()
    required = [scene / f for f in ("cfg.yaml", "scene.pth", "ground_param.pkl")]
    for actor in cfg["plan_list"]:
        required.extend(cars / actor[5] / f for f in ("gs.pth", "wlh.json"))
        if actor[6] == "UnicyclePlanner":
            required.append(scene / f"unicycle_{actor[7]['uc_id']}.pth")
    errors = [{"id": row["id"], "missing": str(p)}
              for p in required if not p.is_file() or p.stat().st_size == 0]
    if row["load_HD_map"]:
        cache = (prepared / "nusc_map_cache/nusc_trainval").resolve()
        for p in (cache / "scenes_list.dill", cache / "maps", cache / row["scene"]):
            if not p.exists() or (p.is_file() and p.stat().st_size == 0):
                errors.append({"id": row["id"], "missing": str(p)})
    return errors
