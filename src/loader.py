import time
from collections import defaultdict
from sys import stderr
from types import NoneType
from typing import Callable
import os

from torch.utils.data import IterableDataset, DataLoader, get_worker_info
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import re
import xml.etree.ElementTree as ET

def scan_files(root_dir):
    xodr_files = []
    json_files = []
    stack = [root_dir]

    while stack:
        current = stack.pop()
        with os.scandir(current) as it:
            for entry in it:
                if entry.is_dir(follow_symlinks=False):
                    stack.append(entry.path)
                elif entry.is_file(follow_symlinks=False):
                    name = entry.name
                    if name.endswith(".xodr"):
                        xodr_files.append(entry.path)
                    elif name.endswith(".json"):
                        json_files.append(entry.path)

    return xodr_files, json_files


def extract_xodr_id(filepath, xodr_id_regex: re.Pattern[bytes]):
    with open(filepath, "rb") as f:
        head = f.read(256)
        match = xodr_id_regex.search(head)
        if match:
            return filepath, match.group(1).decode("utf-8")

        f.seek(0)
        for _, elem in ET.iterparse(f, events=("end",)):
            if elem.tag == "sdc_test_info" and "test_id" in elem.attrib:
                return filepath, elem.attrib["test_id"]
            elem.clear()

    return filepath, None


def extract_json_id(filepath, json_id_regex: re.Pattern[bytes]):
    with open(filepath, "rb") as f:
        head = f.read(128)
        if not head:  # File vuoto (0 byte)
            return filepath, None

        match = json_id_regex.search(head)
        if match:
            return filepath, match.group(1).decode("utf-8")

        f.seek(0)
        try:
            data = json.load(f)
        except json.JSONDecodeError:
            return filepath, None

        return filepath, data.get("test_id")

set_f_param = lambda func, **kwargs: \
                lambda *args, **fkwargs: (
                    func(*args, **(kwargs | fkwargs)))

def build_index(directory:str, n_workers:int = 3):
    xodr_id_regex = re.compile(rb'<sdc_test_info\b[^>]*?\btest_id\s*=\s*["\']([^"\']+)["\']')
    json_id_regex = re.compile(rb'"test_id"\s*:\s*"([^"]+)"')

    xodr_files, json_files = scan_files(directory)

    index = defaultdict(dict)
    # index = dict()

    with ThreadPoolExecutor(max_workers=n_workers) as executor:
        for path, test_id in executor.map(set_f_param(extract_xodr_id, xodr_id_regex=xodr_id_regex), xodr_files):
            if test_id is not None:
                index[test_id]["xodr"] = path
        for path, test_id in executor.map(set_f_param(extract_json_id, json_id_regex=json_id_regex), json_files):
            if test_id is not None:
                index[test_id]["json"] = path

    return index

def reference_line(tree: ET.ElementTree) -> list[list[float]]:
    plan_view = tree.find(".//planView")
    if plan_view is None:
        return []

    points = []
    for point in plan_view:
        x = point.attrib.get("x")
        y = point.attrib.get("y")
        if x not in (None, "None", "") and y not in (None, "None", ""):
            points.append([float(x), float(y)])
    return points

def _get_test_info(tree: ET.ElementTree) -> dict:
    elem = tree.find(".//sdc_test_info")
    return elem.attrib if elem is not None else {}


def test_duration(tree: ET.ElementTree) -> float | None:
    val = _get_test_info(tree).get("test_duration")
    if val in (None, "None", ""):
        return None
    try:
        return float(val)
    except ValueError:
        return None


def test_outcome(tree: ET.ElementTree) -> str | None:
    val = _get_test_info(tree).get("test_outcome")
    return None if val in (None, "None", "") else val


def test_validity(tree: ET.ElementTree) -> bool | None:
    val = _get_test_info(tree).get("is_valid")
    if val in (None, "None", ""):
        return None
    return val.lower() == "true"


def test_id(tree: ET.ElementTree) -> str | None:
    val = _get_test_info(tree).get("test_id")
    return None if val in (None, "None", "") else val


def trajectory(simdata: dict) -> list:
    frames = simdata.get("simulation_data") or []
    return [[tf["position"][0], tf["position"][1]] for tf in frames]


def time_stamps(simdata: dict) -> list:
    frames = simdata.get("simulation_data") or []
    return [tf["time"] for tf in frames]

def simulation_id(simdata: dict) -> str | None:
    val = simdata.get("test_id")
    return None if val in (None, "None", "") else val

__road_properties = [reference_line, test_duration, test_outcome, test_validity, test_id]
__behaviour_properties = [trajectory, time_stamps, simulation_id]

def extract_xodr_fast(xodr_file: str | NoneType) -> dict:
    if xodr_file is None:
        return {}
    result = {
        "reference_line": [],
        "test_duration": None,
        "test_outcome": None,
        "test_validity": None,
    }

    try:
        for _, elem in ET.iterparse(xodr_file, events=("end",)):
            tag = elem.tag
            if tag == "sdc_test_info":
                attrib = elem.attrib
                dur = attrib.get("test_duration")
                if dur not in (None, "None", ""):
                    try:
                        result["test_duration"] = float(dur)
                    except ValueError:
                        pass

                outcome = attrib.get("test_outcome")
                if outcome not in (None, "None", ""):
                    result["test_outcome"] = outcome

                valid = attrib.get("is_valid")
                if valid not in (None, "None", ""):
                    result["test_validity"] = valid.lower() == "true"

                elem.clear()

            elif tag == "planView":
                points = []
                for point in elem:
                    x = point.attrib.get("x")
                    y = point.attrib.get("y")
                    if x not in (None, "None", "") and y not in (None, "None", ""):
                        points.append([float(x), float(y)])
                result["reference_line"] = points
                # Interrompe subito: non serve parsare <lanes>, <signals>, ecc.
                break

            elif tag not in ("geometry", "line", "arc", "spiral", "poly3", "paramPoly3"):
                # Libera la memoria dei tag già chiusi fuori da planView
                elem.clear()

    except ET.ParseError as e:
        print(f"[WARN] XODR corrotto ({xodr_file}): {e}", file=stderr)

    return result

try:
    import orjson
    def _load_json(path: str) -> dict:
        with open(path, "rb") as f:
            return orjson.loads(f.read())
except ImportError:
    def _load_json(path: str) -> dict:
        with open(path, "rb") as f:
            return json.load(f)

def extract_json_fast(json_file: str|NoneType) -> dict:
    if json_file is None:
        return {}
    try:
        simdata = _load_json(json_file)
    except Exception as e:
        print(f"[WARN] JSON corrotto ({json_file}): {e}", file=stderr)
        return {"trajectory": [], "time_stamps": []}

    frames = simdata.get("simulation_data") or []
    traj = []
    stamps = []
    for tf in frames:
        pos = tf["position"]
        traj.append([pos[0], pos[1]])
        stamps.append(tf["time"])

    return {"trajectory": traj, "time_stamps": stamps}

def extract_properties(xodr_file: str | NoneType, json_file: str | NoneType, properties: list[Callable]):
    xodr_obj = None
    json_obj = None
    result = dict()

    for get_property in properties:
        if xodr_file is not None and get_property in __road_properties:
            if xodr_obj is None:
                try:
                    xodr_obj = ET.parse(xodr_file)
                except ET.ParseError as e:
                    print(f"[WARN] XODR vuoto o corrotto ({xodr_file}): {e}", file=stderr)
                    xodr_file = None
                    continue
            result[get_property.__name__] = get_property(xodr_obj)

        elif json_file is not None and get_property in __behaviour_properties:
            if json_obj is None:
                try:
                    with open(json_file, "r", encoding="utf-8") as fj:
                        json_obj = json.load(fj)
                except json.JSONDecodeError as e:
                    print(f"[WARN] JSON vuoto o corrotto ({json_file}): {e}", file=stderr)
                    json_file = None
                    continue
            result[get_property.__name__] = get_property(json_obj)

    return result

class SensoDatLoader(IterableDataset):
    def __init__(self, path:str, save_index:bool = True, force_indexing:bool = False):
        super(SensoDatLoader, self).__init__()
        self.path = path
        p = Path(path)
        assert p.exists(), f"{self.__class__.__name__} Path does not exist"
        assert p.is_dir(), f"{self.__class__.__name__} Path is not a directory"
        index_path = Path(f"{path}/.{p.name}.eagle_index")
        if not index_path.exists() or force_indexing:
            self.index = build_index(self.path, n_workers=3)
            if save_index:
                try:
                    with open(index_path, "w") as f:
                        json.dump(self.index, f, indent=4)
                except PermissionError:
                    print("Could not save index due to lack of writing permissions", file=stderr)
        else:
            with open(index_path, "r") as f:
                self.index = json.load(f)

    def __iter__(self):
        worker_info = get_worker_info()
        if worker_info is not None:
            worker_id = worker_info.id
            n_workers = worker_info.num_workers
        else:
            n_workers = 1
            worker_id = 0
        ids = list(self.index.keys())
        for i in range(worker_id, len(ids), n_workers):
            xodr_file = self.index[ids[i]].get("xodr")
            json_file = self.index[ids[i]].get("json")
            yield {"test_id":ids[i]} | extract_xodr_fast(xodr_file) | extract_json_fast(json_file)

def identity_collate(batch):
    return batch

if __name__ == '__main__':
    # ds = MyIterableDataset("D:\\SensoDat\\mt_set_2")
    # result = dict(DataLoader(ds, num_workers=2, collate_fn=lambda batch: batch))
    # print(result)
    # for mtset in Path("D:\\SensoDat").iterdir():
    #     print(f"{mtset}: {len(index(mtset))}")
    # t0 = time.perf_counter()
    # print(len(build_index(r"D:\SensoDat")))
    # t1 = time.perf_counter()
    # print(f"{t1 - t0} seconds")
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    dataset = SensoDatLoader("D:\\SensoDat")
    print('dataset created')
    loader = DataLoader(
        dataset,
        batch_size=128,
        num_workers=10,
        prefetch_factor=2,
        collate_fn=identity_collate,
    )
    print('loader created')
    # print(len(list(loader)))
    t0 = time.perf_counter()
    for batch in loader:
        ...
    t1 = time.perf_counter()
    print(f"{t1 - t0} seconds")