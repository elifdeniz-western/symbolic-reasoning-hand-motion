"""Single entry point for geometry, empirical analysis and nonlinear certification."""
import argparse
import os
import subprocess
import sys
from project_paths import ROOT

COMMANDS = {
    'angles': 'certification.cli',
    'make-rom-input': 'certification.cli',
    'make-extension-input': 'certification.cli',
    'certify-rom': 'certification.cli',
    'certify-extensions': 'certification.cli',
    'replay': 'certification.cli',
    'limit-sensitivity': 'validation.limit_sensitivity',
    'representative-pose': 'analyses.representative_pose.run',
    'dataset': 'analyses.dataset_102.102final',
    'neutral-to-target': 'analyses.neutral_to_target.Neutral_target_activation_final',
    'sampling': 'analyses.sampling_comparison.Python_baseline_comparison',
    'dynamics': 'analyses.dynamics.Dynamics_sensitivity',
    'observability': 'validation.observability.Observability_threshold_sensitivity',
    'rom-limits': 'validation.rom_limits.ROM_limit_sensitivity',
    'activation-cancellation': 'validation.activation_cancellation.Activation_cancellation_audit',
    'empirical-remainder': 'validation.remainder.Empirical_remainder_audit',
    'remainder-allowance': 'validation.remainder.Remainder_allowance_diagnostic',
    'strengthened-pilot': 'validation.remainder.Strengthened_remainder_pilot',
    'strengthened-dataset': 'validation.remainder.Strengthened_remainder_dataset',
    'certified-error': 'validation.remainder.Certified_remainder_pilot',
    'reassess-extensions': 'analyses.extension_reassessment.run',
    'check-reassessment': 'analyses.extension_reassessment.check_results',
}


def main():
    if not __debug__ or os.environ.get('PYTHONOPTIMIZE') not in (None, '', '0'):
        raise SystemExit('Do not use Python optimization: certification checks require assertions.')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=COMMANDS)
    parser.add_argument('options', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    module = COMMANDS[args.command]
    if args.command == 'representative-pose' and args.options:
        if args.options == ['--help']:
            print('Run the embedded pose, Z3 queries and nonlinear searches with fixed full-analysis settings. No options.')
            return 0
        parser.error('representative-pose accepts no options')
    options = ([args.command] if module == 'certification.cli' else []) + args.options
    # Keep paths supplied by the caller relative to their current directory.
    env = dict(os.environ)
    env['PYTHONPATH'] = str(ROOT) + os.pathsep + env.get('PYTHONPATH', '')
    return subprocess.call([sys.executable, '-m', module, *options], env=env)


if __name__ == '__main__':
    raise SystemExit(main())
