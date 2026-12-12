"""Frozen Bonsai text transformer and a low-rank update of selected output rows."""

import sys, json, time
import numpy as np
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx_lm.models.qwen3_5 import TextModel, TextModelArgs
from tokenizers import Tokenizer
from jinja2.sandbox import ImmutableSandboxedEnvironment
from resources import MODEL, model_files

PROMPTS = [
    "Решите задание по химии. Дайте краткий ответ.\n",
    "Решите задачу по химии. Ответьте только числом или последовательностью цифр без пробелов. Не пишите пояснений и единиц измерения. Десятичный разделитель — запятая.\n",
]
PROMPTS.append(PROMPTS[1])
MAX = 16


class Update(nn.Module):
    def __init__(self, width, rows, rank=8):
        super().__init__()
        self.A = mx.random.normal((width, rank)) * 0.01
        self.B = mx.zeros((rank, rows))

    def __call__(self, h):
        return h.astype(mx.float32) @ self.A @ self.B


class Chemistry:
    def __init__(self):
        model_files()
        sys.path.insert(0, str(MODEL / "runtime"))
        from runtime import Packed

        cfg = json.loads((MODEL / "config.json").read_text())
        self.model = m = TextModel(TextModelArgs.from_dict(cfg["text_config"]))
        assert m.args.tie_word_embeddings
        weights = {
            k.removeprefix("language_model."): v
            for k, v in mx.load(str(MODEL / "model.safetensors")).items()
            if k.startswith("language_model.")
        }
        for rec in cfg["modules"]:
            path = rec["path"]
            parts = path.split(".")
            layer = m
            for key in parts[:-1]:
                layer = layer[int(key)] if key.isdigit() else getattr(layer, key)
            params = [weights[path + "." + s] for s in ("weight", "scales", "biases")]
            setattr(
                layer,
                parts[-1],
                Packed(
                    params, rec["block"], weights.get(path + ".signs"), rec["embedding"], mx.float16
                ),
            )
        m.load_weights(list(weights.items()), strict=True)
        m.freeze()
        m.eval()
        mx.eval(m.parameters())
        self.eos = json.loads((MODEL / "generation_config.json").read_text())["eos_token_id"]
        self.tok = Tokenizer.from_file(str(MODEL / "tokenizer.json"))
        self.template = ImmutableSandboxedEnvironment(
            trim_blocks=True, lstrip_blocks=True
        ).from_string((MODEL / "chat_template.jinja").read_text())
        self.rows = [self.encode(x)[0] for x in "0123456789,"] + [self.eos[0]]
        self.ids = mx.array(self.rows)
        self.width = m.args.hidden_size
        self.head = m.model.embed_tokens.as_linear

    def encode(self, text):
        return self.tok.encode(text, add_special_tokens=False).ids

    def prompt(self, q, version):
        rendered = self.template.render(
            messages=[dict(role="user", content=PROMPTS[version] + q)],
            add_generation_prompt=True,
            enable_thinking=False,
        )
        return self.encode(rendered)

    def adapter(self, path=None):
        net = Update(self.width, len(self.rows))
        if path:
            net.load_weights(str(path), strict=True)
        return net

    def generate(self, q, version, update=None):
        if not q:
            return "", 0
        tokens = self.prompt(q, version)
        out = []
        cache = self.model.make_cache()
        for _ in range(MAX):
            hidden = self.model.model(mx.array([tokens]), cache=cache)[:, -1, :]
            logits = self.head(hidden).astype(mx.float32)
            if update is not None:
                logits = logits.at[:, self.ids].add(update(hidden))
            token = mx.argmax(logits, axis=-1).item()
            if token in self.eos:
                break
            if version == 2 and "\n" in self.tok.decode([token], skip_special_tokens=False):
                break
            out.append(token)
            tokens = [token]
        return self.tok.decode(out, skip_special_tokens=False), len(out)

    def supervised(self, rows, version):
        states, logits, truth = [], [], []
        for i, row in enumerate(rows):
            prefix = self.prompt(row["question"], version)
            answer = self.encode(row["key"]) + [self.eos[0]]
            hidden = self.model.model(
                mx.array([prefix + answer[:-1]]), cache=self.model.make_cache()
            )[0, len(prefix) - 1 :]
            base = self.head(hidden).astype(mx.float32)
            # All untouched logits contribute exactly through the last log-sum-exp.
            selected = base[:, self.ids]
            base[:, self.ids] = -mx.inf
            compact = mx.concatenate([selected, mx.logsumexp(base, axis=1, keepdims=True)], axis=1)
            mx.eval(hidden, compact)
            states.append(hidden)
            logits.append(compact)
            truth.extend(self.rows.index(t) for t in answer)
            if i % 16 == 0:
                print("encoded", i + 1, flush=True)
        return mx.concatenate(states), mx.concatenate(logits), mx.array(truth)


def tune(engine, examples, version):
    mx.random.seed(625)
    rng = np.random.default_rng(625)
    net = engine.adapter()
    opt = optim.Adam(learning_rate=0.002)

    def objective(net, h, base, y):
        scores = mx.concatenate([base[:, :-1] + net(h), base[:, -1:]], axis=1)
        return nn.losses.cross_entropy(scores, y, reduction="mean")

    gradient = nn.value_and_grad(net, objective)
    start = time.perf_counter()
    h, base, y = engine.supervised(examples, version)
    mx.eval(h, base, y)
    encoding = time.perf_counter() - start
    elapsed = 0
    history = []
    for epoch in range(1, 9):
        start = time.perf_counter()
        order = rng.permutation(len(y))
        for i in range(0, len(order), 32):
            idx = mx.array(order[i : i + 32])
            loss, grad = gradient(net, h[idx], base[idx], y[idx])
            opt.update(net, grad)
            mx.eval(net.parameters(), opt.state)
        err = objective(net, h, base, y).item()
        elapsed += time.perf_counter() - start
        history.append(
            dict(
                epoch=epoch,
                loss=err,
                training_seconds=elapsed,
                encoding_seconds=encoding,
                tokens=len(y),
                parameters=sum(a.size for a in net.parameters().values()),
            )
        )
        if epoch in [1, 4, 8]:
            yield epoch, net, history.copy()
