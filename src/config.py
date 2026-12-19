"""실험 설정(Config) 관리 모듈.

YAML 파일을 계층적 Config 객체로 로드하고, 저장하고,
dot-notation override를 적용하는 기능을 제공한다.

주요 API::

    from src.config import Config, load_config, save_config

    # YAML 로드
    cfg = load_config("config/single_model.yaml")

    # dot-notation 접근
    cfg.model.name          # "convnextv2_tiny.fcmae_ft_in22k_in1k"
    cfg.optimizer.lr        # 0.0001

    # dict-style 접근 (동일)
    cfg["model"]["name"]

    # 값 수정
    cfg.data.pad_ratio = 0.1

    # 파일을 고치지 않고 값만 덮어쓰기
    cfg = load_config("config/single_model.yaml",
                      overrides=["data.pad_ratio=0.1", "loss.type=cb_loss"])

    # YAML 저장
    save_config(cfg, "checkpoints/my_run/config.yaml")
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

# ===========================================================================
# Config 클래스
# ===========================================================================


class Config:
    """중첩 딕셔너리를 dot-notation으로 접근할 수 있게 감싸는 설정 객체.

    dict-style 접근(``cfg["key"]``)과 attribute-style 접근(``cfg.key``) 모두 지원한다.
    중첩된 dict는 자동으로 Config 인스턴스로 변환된다.

    Parameters
    ----------
    d : dict
        설정 값이 담긴 (중첩) 딕셔너리.

    Examples
    --------
    >>> cfg = Config({"model": {"name": "convnext_tiny", "num_classes": 5}})
    >>> cfg.model.name
    'convnext_tiny'
    >>> cfg["model"]["num_classes"]
    5
    >>> cfg.model.name = "convnext_base"
    >>> cfg.to_dict()["model"]["name"]
    'convnext_base'
    """

    def __init__(self, d: dict) -> None:
        # _data를 object.__setattr__로 초기화해 __setattr__ 재귀 방지
        object.__setattr__(self, "_data", {})
        for k, v in d.items():
            self._data[str(k)] = Config(v) if isinstance(v, dict) else v

    # ── attribute-style access ────────────────────────────────────────────────
    def __getattr__(self, key: str) -> Any:
        try:
            return object.__getattribute__(self, "_data")[key]
        except KeyError:
            raise AttributeError(
                f"Config에 '{key}' 키가 없습니다. "
                f"사용 가능한 키: {list(self._data.keys())}"
            )

    def __setattr__(self, key: str, value: Any) -> None:
        if key == "_data":
            object.__setattr__(self, key, value)
        else:
            self._data[key] = Config(value) if isinstance(value, dict) else value

    def __delattr__(self, key: str) -> None:
        try:
            del self._data[key]
        except KeyError:
            raise AttributeError(f"Config에 '{key}' 키가 없습니다.")

    # ── dict-style access ─────────────────────────────────────────────────────
    def __getitem__(self, key: str) -> Any:
        try:
            return self._data[key]
        except KeyError:
            raise KeyError(f"Config에 '{key}' 키가 없습니다.")

    def __setitem__(self, key: str, value: Any) -> None:
        self._data[key] = Config(value) if isinstance(value, dict) else value

    def __delitem__(self, key: str) -> None:
        del self._data[key]

    def __contains__(self, key: str) -> bool:
        return key in self._data

    def __iter__(self):
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __repr__(self) -> str:
        return f"Config({self.to_dict()})"

    # ── dict 호환 메서드 ──────────────────────────────────────────────────────
    def keys(self):
        return self._data.keys()

    def values(self):
        return self._data.values()

    def items(self):
        return self._data.items()

    def get(self, key: str, default: Any = None) -> Any:
        return self._data.get(key, default)

    # ── 직렬화 / 복사 ─────────────────────────────────────────────────────────
    def to_dict(self) -> dict:
        """Config를 중첩 dict로 변환한다.

        Returns
        -------
        dict
            JSON / YAML 직렬화가 가능한 순수 딕셔너리.
        """
        out: dict = {}
        for k, v in self._data.items():
            out[k] = v.to_dict() if isinstance(v, Config) else v
        return out

    def copy(self) -> "Config":
        """깊은 복사본을 반환한다."""
        return Config(copy.deepcopy(self.to_dict()))


# ===========================================================================
# 로드 / 저장 / 오버라이드
# ===========================================================================


def load_config(
    path: str | Path,
    overrides: list[str] | None = None,
) -> Config:
    """YAML 파일을 로드하고 Config 객체를 반환한다.

    Parameters
    ----------
    path : str | Path
        YAML 설정 파일 경로 (``config/single_model.yaml`` 등).
    overrides : list[str] | None, optional
        dot-notation 형식의 오버라이드 문자열 리스트.
        형식: ``"섹션.키=값"`` — YAML 타입 자동 변환 지원.

        예::

            overrides=[
                "data.pad_ratio=0.1",
                "loss.type=cb_loss",
                "optimizer.lr=5e-5",
                "data.val_cam_keys=[1_orb_cam2,2_orb_cam1]",
            ]

    Returns
    -------
    Config
        로드 및 오버라이드가 적용된 Config 객체.

    Raises
    ------
    FileNotFoundError
        지정한 YAML 파일이 없을 때.
    ValueError
        오버라이드 문자열 형식이 ``key=value`` 가 아닐 때,
        또는 키 경로 중간에 비-dict 값이 있을 때.

    Examples
    --------
    >>> cfg = load_config("config/single_model.yaml")
    >>> cfg = load_config("config/single_model.yaml",
    ...                   overrides=["data.pad_ratio=0.1", "loss.type=cb_loss"])
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config 파일을 찾을 수 없습니다: {path}")

    with open(path, "r", encoding="utf-8") as f:
        raw: dict = yaml.safe_load(f) or {}

    if overrides:
        raw = _apply_overrides(raw, overrides)

    return Config(raw)


def save_config(cfg: Config | dict, path: str | Path) -> None:
    """Config 객체(또는 dict)를 YAML 파일로 저장한다.

    부모 디렉토리가 없으면 자동으로 생성한다.

    Parameters
    ----------
    cfg : Config | dict
        저장할 설정 객체 또는 딕셔너리.
    path : str | Path
        저장 경로 (``checkpoints/my_run/config.yaml`` 등).

    Examples
    --------
    >>> save_config(cfg, "checkpoints/my_run/config.yaml")
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    d = cfg.to_dict() if isinstance(cfg, Config) else cfg
    with open(path, "w", encoding="utf-8") as f:
        yaml.dump(d, f, allow_unicode=True, sort_keys=False, default_flow_style=False)


# ===========================================================================
# 내부 헬퍼
# ===========================================================================


def _apply_overrides(d: dict, overrides: list[str]) -> dict:
    """dot-notation override 문자열 리스트를 딕셔너리에 적용한다.

    Parameters
    ----------
    d : dict
        원본 설정 딕셔너리 (deep copy 후 수정).
    overrides : list[str]
        ``"section.key=value"`` 형식의 문자열 리스트.

    Returns
    -------
    dict
        오버라이드가 적용된 딕셔너리.

    Raises
    ------
    ValueError
        ``"="`` 이 없거나, 중간 키가 dict가 아닐 때.
    """
    d = copy.deepcopy(d)
    for override in overrides:
        if "=" not in override:
            raise ValueError(
                f"오버라이드 형식 오류: '{override}'\n"
                "올바른 형식: 'section.key=value' (예: 'data.pad_ratio=0.1')"
            )
        key_path, _, raw_value = override.partition("=")
        keys = [k.strip() for k in key_path.strip().split(".")]
        value = _parse_yaml_value(raw_value.strip())

        # 중간 경로 탐색 / 생성
        node = d
        for k in keys[:-1]:
            if k not in node:
                node[k] = {}
            if not isinstance(node[k], dict):
                raise ValueError(
                    f"오버라이드 경로 오류: '{key_path}' — "
                    f"'{k}'가 dict가 아니라 값({node[k]!r})입니다."
                )
            node = node[k]
        node[keys[-1]] = value

    return d


def _parse_yaml_value(s: str) -> Any:
    """YAML safe_load를 사용해 문자열을 Python 타입으로 변환한다.

    ``null`` → ``None``, ``true/false`` → ``bool``,
    숫자 문자열 → ``int / float``,
    그 외 → ``str`` 으로 변환된다.

    Parameters
    ----------
    s : str
        변환할 원시 문자열.

    Returns
    -------
    Any
        변환된 Python 값.

    Notes
    -----
    ``yaml.safe_load``가 ``5e-5`` 같은 지수 표기법 문자열을 ``str``로 반환하는
    엣지 케이스가 있다. 이를 보완하기 위해 ``str`` 반환 시 ``int`` → ``float``
    순으로 명시적 변환을 추가로 시도한다.
    """
    try:
        parsed = yaml.safe_load(s)
    except yaml.YAMLError:
        return s

    # yaml이 str을 반환한 경우: int → float 순으로 추가 변환 시도
    # (예: "5e-5"는 yaml에서 str로 파싱되지만 float("5e-5")는 유효함)
    if isinstance(parsed, str):
        try:
            return int(parsed)
        except ValueError:
            pass
        try:
            return float(parsed)
        except ValueError:
            pass

    return parsed
