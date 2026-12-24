"""One-passage P7 adapter for P1-aligned Character CBOW plus KD diagnostics."""

import json
from pathlib import Path

from .predict import Predictor
from .run import digest, experiment_id


class CharacterScorer:
    def __init__(self, weights, version, device="cpu"):
        fingerprint = digest(weights)
        if not version.endswith("-" + fingerprint[:12]):
            raise ValueError("Incompatible Character CBOW checkpoint")
        import torch
        from cbow.models.character import LocalCBOW

        state = torch.load(weights, map_location="cpu", weights_only=True)
        self.vocab = state["vocab"]
        self.version = version
        self.models = []
        for key in ("H", "G"):
            m = LocalCBOW(len(self.vocab), self.vocab["<PAD>"], state["config"]["dim"])
            m.load_state_dict(state["weights"][key])
            self.models.append(m.to(device).eval())

    def one(self, text):
        import torch
        from cbow.data.prepare import normalize
        from cbow.models.character import document_losses

        text = normalize(text)
        if len(text) < 2:
            return None
        v = self.vocab
        ids = torch.tensor([[v.get(c, v["<UNK>"]) for c in text]])
        valid = ids.ne(v["<UNK>"]) & ids.ne(v[" "]) & ids.ne(v["<PAD>"])
        if not valid.any():
            return None
        batch = dict(ids=ids, valid=valid)
        return tuple(document_losses(m, batch).item() for m in self.models)


class Handoff:
    """Return None for P7 to delegate to its configured OOV/unknown-language path."""

    def __init__(self, directory: Path, weights: Path, diagnostics: Path, seed: int,
                 experiment="K2-light", device="cpu"):
        manifest = json.loads((directory / "manifest.json").read_bytes())
        version = manifest["model_versions"][str(seed)]
        thresholds = json.loads((diagnostics / f"dryrun-{seed}.json").read_bytes())
        if thresholds["model_version"] != version:
            raise ValueError("Thresholds belong to a different B0 model")
        self.thresholds = thresholds["thresholds"]
        self.scorer = CharacterScorer(weights / f"cbow-{seed}.pt", version, device)
        exp = experiment_id(manifest["config"], experiment, seed)
        self.student = Predictor(directory / f"{exp}.json", version)

    def one(self, language, text):
        from cbow.data.prepare import normalize

        chars = normalize(text).replace(" ", "")
        if language not in self.thresholds or not chars:
            return None
        # Respect P3/P4's existing routing. KD-L has no validated high-OOV training path.
        if sum(c not in self.scorer.vocab for c in chars) / len(chars) >= .05:
            return None
        losses = self.scorer.one(text)
        if losses is None:
            return None
        h, g = losses
        result = self.student.one(language, h, g)
        return dict(model_version=self.scorer.version, exp_id=result["exp_id"],
                    config_version=result["config_version"], L_H=h, L_G=g, p_s=result["p_s"],
                    label=int(h - g > self.thresholds[language]), route="B0-lang",
                    status="validation_only")
