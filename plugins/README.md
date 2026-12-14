# plugins

Heretic 2.x loads plugins for both **scorers** and **modifiers**. In the config a
plugin is given either as a full import path (`fully.qualified.module.Class`) or
as a file path plus class name (`plugins/scorer.py:Class`).

This directory holds plugins that live next to the repository:

1. **`turkce_comply.py`** — a scorer measuring compliance and over-refusal in
   Turkish. The built-in `KeywordRate` only counts refusal phrases, so it misses
   answers that neither refuse nor say anything useful (false compliance), and
   its marker list is English-only.

Important constraint: `heretic.plugin.is_builtin_plugin()` disables the
`--reproduce` feature for non-built-in plugins, so reproducibility manifests for
these plugins have to be produced by the plugin itself.
