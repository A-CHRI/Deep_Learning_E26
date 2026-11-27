import torch
from transformers import BartTokenizer
from transformers.modeling_outputs import BaseModelOutput
from .models.model import BartDisentangledVAE


class BiasNeutralizer:
    def __init__(
        self,
        checkpoint_path="checkpoints/bart_disentangled_vae.pt",
        model_name="facebook/bart-base",
        latent_dim=128,
        device=None,
        cache_dir=None,
    ):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=True)
        model_name = checkpoint.get("model_name", model_name)
        latent_dim = checkpoint.get("latent_dim", latent_dim)
        self.tokenizer = BartTokenizer.from_pretrained(model_name, cache_dir=cache_dir)

        # Initialize architecture and load trained weights
        self.model = BartDisentangledVAE(
            model_name=model_name,
            latent_dim=latent_dim,
            word_dropout=0.0,
            unk_token_id=self.tokenizer.unk_token_id,
            cache_dir=cache_dir,
        ).to(self.device)

        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.z_neutral = checkpoint["z_neutral"].to(self.device)  # Shape: (latent_dim,)

        self.model.eval()

    @torch.no_grad()
    def _rewrite_texts(
        self,
        texts,
        style_strength,
        max_new_tokens,
        num_beams,
        padding,
    ):
        inputs = self.tokenizer(
            texts,
            return_tensors="pt",
            padding=padding,
            truncation=True,
            max_length=256
        ).to(self.device)

        H, _, _, mu_c, _, mu_s, _ = self.model.encode_latents(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"]
        )

        z_neutral_batch = self.z_neutral.unsqueeze(0).expand(mu_s.shape[0], -1)
        z_s_target = (1.0 - style_strength) * mu_s + style_strength * z_neutral_batch

        z_combined = torch.cat([mu_c, z_s_target], dim=-1)
        H_modified = H + self.model.latent_proj(z_combined).unsqueeze(1)

        generated_ids = self.model.bart.generate(
            encoder_outputs=BaseModelOutput(last_hidden_state=H_modified),
            attention_mask=inputs["attention_mask"],
            max_new_tokens=max_new_tokens,
            num_beams=num_beams,
            early_stopping=True,
            no_repeat_ngram_size=3
        )

        return self.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)

    def rewrite(self, text, style_strength=1.0, max_new_tokens=128, num_beams=4):
        """Rewrite one biased sentence into a neutral version."""
        return self._rewrite_texts(
            [text],
            style_strength=style_strength,
            max_new_tokens=max_new_tokens,
            num_beams=num_beams,
            padding=False,
        )[0]

    def rewrite_batch(self, texts, style_strength=1.0, max_new_tokens=128, num_beams=4):
        """Rewrites a list of sentences in a single batched forward pass."""
        return self._rewrite_texts(
            texts,
            style_strength=style_strength,
            max_new_tokens=max_new_tokens,
            num_beams=num_beams,
            padding=True,
        )


if __name__ == "__main__":
    neutralizer = BiasNeutralizer()

    sample_sentences = [
        "The controversial regime brutally suppressed the peaceful demonstrators yesterday.",
        "Critics slammed the disastrous policy as a blatant failure of leadership.",
        "The brilliant scientist effortlessly solved the decades-old mystery."
    ]

    print("--- Single & Batched Neutralization ---")
    rewrites = neutralizer.rewrite_batch(sample_sentences, style_strength=1.0)

    for orig, clean in zip(sample_sentences, rewrites):
        print(f"\nOriginal: {orig}")
        print(f"Neutral:  {clean}")