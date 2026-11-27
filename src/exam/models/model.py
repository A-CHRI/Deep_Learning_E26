import torch
import torch.nn as nn
from transformers import BartForConditionalGeneration, BartTokenizer
from transformers.modeling_outputs import BaseModelOutput
from .layers import grad_reverse, reparameterize


class BartDisentangledVAE(nn.Module):
    def __init__(
        self,
        model_name="facebook/bart-base",
        latent_dim=128,
        word_dropout=0.2,
        unk_token_id=None,
        cache_dir=None,
    ):
        super().__init__()
        self.bart = BartForConditionalGeneration.from_pretrained(
            model_name,
            cache_dir=cache_dir,
        )
        hidden_dim = self.bart.config.d_model
        self.word_dropout = word_dropout
        if unk_token_id is None:
            unk_token_id = BartTokenizer.from_pretrained(
                model_name,
                cache_dir=cache_dir,
            ).unk_token_id
        if unk_token_id is None:
            raise ValueError(f"Tokenizer for {model_name!r} does not define an unknown token.")
        self.unk_token_id = unk_token_id

        # Content (z_c) and Style (z_s) projection heads
        self.fc_mu_c = nn.Linear(hidden_dim, latent_dim)
        self.fc_var_c = nn.Linear(hidden_dim, latent_dim)
        self.fc_mu_s = nn.Linear(hidden_dim, latent_dim)
        self.fc_var_s = nn.Linear(hidden_dim, latent_dim)

        # Latent fusion bridge back to BART's hidden dimension
        self.latent_proj = nn.Linear(latent_dim * 2, hidden_dim)

        # Auxiliary Classifiers
        self.style_classifier = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.ReLU(),
            nn.Linear(latent_dim, 2)
        )
        self.adv_classifier = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.ReLU(),
            nn.Linear(latent_dim, 2)
        )

    def _apply_word_dropout(self, labels):
        """Randomly replaces decoder input tokens with <unk> during training."""
        if not self.training or self.word_dropout <= 0.0:
            return None

        # Shift labels right to create decoder_input_ids
        decoder_input_ids = self.bart.prepare_decoder_input_ids_from_labels(labels)
        prob = torch.rand(decoder_input_ids.shape, device=decoder_input_ids.device)
        
        # Avoid masking special tokens (bos=0, pad=1, eos=2)
        special_mask = (decoder_input_ids <= 2)
        drop_mask = (prob < self.word_dropout) & (~special_mask)
        
        decoder_input_ids = decoder_input_ids.masked_fill(drop_mask, self.unk_token_id)
        return decoder_input_ids

    def encode_latents(self, input_ids, attention_mask):
        encoder_outputs = self.bart.model.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        H = encoder_outputs.last_hidden_state

        # Mean-pool valid tokens (ignoring padding)
        mask_expanded = attention_mask.unsqueeze(-1).float()
        h_pooled = (H * mask_expanded).sum(dim=1) / mask_expanded.sum(dim=1).clamp(min=1e-9)

        mu_c, logvar_c = self.fc_mu_c(h_pooled), self.fc_var_c(h_pooled)
        mu_s, logvar_s = self.fc_mu_s(h_pooled), self.fc_var_s(h_pooled)

        z_c = reparameterize(mu_c, logvar_c)
        z_s = reparameterize(mu_s, logvar_s)
        return H, z_c, z_s, mu_c, logvar_c, mu_s, logvar_s

    def forward(self, input_ids, attention_mask, labels=None, alpha=1.0, z_s_override=None):
        H, z_c, z_s, mu_c, logvar_c, mu_s, logvar_s = self.encode_latents(input_ids, attention_mask)

        if z_s_override is not None:
            z_s = z_s_override

        # Auxiliary predictions
        style_logits = self.style_classifier(z_s)
        adv_logits = self.adv_classifier(grad_reverse(z_c, alpha))

        # Inject combined latents into encoder hidden states
        z_combined = torch.cat([z_c, z_s], dim=-1)
        H_modified = H + self.latent_proj(z_combined).unsqueeze(1)

        decoder_input_ids = self._apply_word_dropout(labels) if labels is not None else None

        outputs = self.bart(
            encoder_outputs=BaseModelOutput(last_hidden_state=H_modified),
            attention_mask=attention_mask,
            decoder_input_ids=decoder_input_ids,
            labels=labels
        )

        return {
            "recon_loss": outputs.loss,
            "logits": outputs.logits,
            "mu_c": mu_c, "logvar_c": logvar_c,
            "mu_s": mu_s, "logvar_s": logvar_s,
            "style_logits": style_logits,
            "adv_logits": adv_logits,
            "z_c": z_c, "z_s": z_s
        }