# Monetization Ladder (Staged Plan)

> Status: Planning document only. Zero billing, payment links, or paid tiers are active.

This staged roadmap pairs the open-source distribution harness (`bench/`, `arena/`, `training/`) with sustainable hosted services on [doesitrunlocal.com](https://doesitrunlocal.com):

1. **Free Self-Host (Distribution)**
   - The public repository (`bench/`, `arena/`, `training/`) under AGPL-3.0 (draft) lets anyone verify hardware fit, run the multi-game strategy arena locally, and reproduce the Threat-Clock training pipeline.
   - Open-source self-hosting drives adoption and trust, not direct revenue.

2. **Hosted Arena & Bench (`$15–$20/month` SaaS Analog)**
   - `doesitrunlocal.com` remains the public home for full measured hardware receipts and strategy-arena results without requiring users to stand up local servers.
   - A future paid hosted tier would let users submit models, run private eval suites, or query structured receipt APIs without managing their own GPU boxes.

3. **Custom Benches & Self-Hosting Support**
   - Model labs and teams wanting custom hardware profiles measured on dedicated rigs, or hands-on support deploying and securing the arena inside their own stack.

4. **Hugging Face Datasets & DIRL-Tuned Model Releases**
   - Public match-log and replay datasets first (clean, reproducible logs and Elo tables, zero private infra).
   - DIRL-tuned model weights only after passing promotion gates (beating the base model and meeting the `<= 5%` invalid-move gate across the suite, with Diplomacy held out zero-shot).

5. **On-Premise / Enterprise**
   - Air-gapped or VPC-deployed arena and hardware-bench instances for organizations that require evaluation inside their own network boundaries.
