# MixedInput Neural Model Weights License

The neural model weights distributed via MixedInput GitHub Releases
(`mixedinput-neural-models.tar.gz`) are licensed **separately** from the
MixedInput source code repository (which is licensed under GPL-3.0).

## 1. Stage-2 Contextual Rescorer (`rescorer.mlmodelc`, `rescorer_embed.bin`, `rescorer_tokenizer.json`)

**Built with Tencent Hunyuan.**

These files are pruned, quantized, and fine-tuned derivatives of
[`tencent/Hunyuan-0.5B`](https://huggingface.co/tencent/Hunyuan-0.5B-Pretrain)
and remain subject to the **Tencent Hunyuan Community License Agreement**:

- Official license text:
  https://huggingface.co/tencent/Hunyuan-0.5B-Pretrain/blob/main/LICENSE

Key obligations and restrictions under the Tencent Hunyuan Community License Agreement include:

- **Territory**: Does **not** grant rights to users or entities located in the European Union (EU), the United Kingdom (UK), or South Korea.
- **Commercial scale**: Services or products exceeding 100 million monthly active users (MAU) require a separate commercial license from Tencent.
- **Model training restriction**: You may not use the model, its derivatives, or its outputs to improve or train other competing large language models outside the Tencent Hunyuan family.
- **Redistribution**: Any redistribution of these model files or derivatives must include this notice and a copy/link to the Tencent Hunyuan Community License Agreement.

## 2. Stage-1 Streaming Decoder & Calibration Assets (`decoder.mlmodelc`, `decoder_lexicon.bin`, `decoder_vocab.json`, `calibrator.json`, `manifest.json`)

These assets were trained from scratch for MixedInput without any third-party pretrained LLM weights and are released under the **Apache License, Version 2.0**:

- https://www.apache.org/licenses/LICENSE-2.0
