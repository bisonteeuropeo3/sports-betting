"""Leakage-safe feature builders.

Every feature for a match is computed from information available strictly *before* its
kickoff. The team-form/rest features use only each team's earlier matches (enforced with
``shift``/``closed='left'`` rolling windows and covered by a prefix-stability test).
"""
