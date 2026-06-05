# TEP-LVK Scripts

## Full pipeline

```bash
python scripts/steps/run_all_steps.py
```

Runs the canonical `00`-`09` TEP-LVK analysis sequence listed in
`scripts/steps/run_all_steps.py`.

## Step modules

Individual steps live in `scripts/steps/`. See `run_all_steps.py` for the canonical list.

## Site build

```bash
cd site && npm ci && npm run build:markdown
```

Builds the static site and, with the markdown converter, generates the
current manuscript artifact from `site/components/`.
