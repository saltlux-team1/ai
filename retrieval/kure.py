"""CPU inference for the pinned KURE-Sparse-nano checkpoint."""

import json

from scipy.sparse import csr_matrix


def document_lengths(model_path, texts, config):
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(model_path / "tokenizer.json"))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    prefix = config["document_prefix"]
    return [
        len(encoding.ids)
        for start in range(0, len(texts), 256)
        for encoding in tokenizer.encode_batch(
            [prefix + text for text in texts[start : start + 256]]
        )
    ]


class KureEncoder:
    def __init__(self, model_path, config):
        import torch
        from transformers import AutoModelForMaskedLM, AutoTokenizer

        self.torch = torch
        torch.set_num_threads(config["threads"])
        torch.set_num_interop_threads(1)
        self.config = config
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path, local_files_only=True
        )
        self.model = AutoModelForMaskedLM.from_pretrained(
            model_path,
            local_files_only=True,
            dtype=torch.float32,
            attn_implementation="sdpa",
        ).eval()
        pooling_path = model_path / "1_ShiftedTopKSpladePooling" / "config.json"
        pooling = json.loads(pooling_path.read_text(encoding="utf-8"))
        if (
            self.tokenizer.model_max_length != config["max_tokens"]
            or self.tokenizer.truncation_side != "right"
            or pooling["pooling_strategy"] != "max"
            or pooling["activation_function"] != "relu"
            or pooling["top_k"] is not None
            or pooling["embedding_dimension"] != config["dimensions"]
        ):
            raise ValueError("토크나이저 또는 풀링 설정이 고정한 KURE 모델과 다릅니다.")
        self.terms = torch.tensor(pooling["canonical_ids"])
        self.prefix_tokens = pooling["prefix_token_ids"]
        self.masked_terms = torch.tensor(pooling["masked_vocab_ids"])
        self.shift = pooling["logit_shift"]

    def encode(self, texts, kind):
        torch = self.torch
        prefix = self.config[f"{kind}_prefix"]
        tokens = self.tokenizer(
            [prefix + text for text in texts],
            padding=True,
            truncation=True,
            max_length=self.config["max_tokens"],
            return_tensors="pt",
        )
        keep = tokens.attention_mask.bool()
        for token_id in self.prefix_tokens:
            keep &= tokens.input_ids != token_id

        with torch.inference_mode():
            hidden = self.model.model(**tokens).last_hidden_state
            head = self.model.head(hidden)
            rows = []
            for representations, mask in zip(head, keep, strict=True):
                # Shift, ReLU and log1p are monotone. Pooling raw logits first and
                # applying them once per term gives the same max-pooled weights.
                # Decode one document at a time to bound peak logit memory.
                pooled = self.model.decoder(representations[mask]).amax(dim=0)
                pooled[self.masked_terms] = self.shift
                folded = pooled.new_zeros(self.config["dimensions"])
                folded.scatter_reduce_(
                    0, self.terms, pooled, reduce="amax", include_self=False
                )
                rows.append((folded - self.shift).relu_().log1p_())
            sparse = torch.stack(rows).to_sparse().coalesce()
        row_ids, columns = sparse.indices().numpy()
        return csr_matrix(
            (sparse.values().numpy(), (row_ids, columns)), shape=sparse.shape
        )
