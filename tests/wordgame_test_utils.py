"""Load WordGame bridged driver definitions without importing the local-model stack."""

from tests.jbf_test_utils import load_jbf_core


CORE = load_jbf_core('wordgame', 'WordGameConfig', 'WordGameAttack')
