# ================================ PARAMS ================================

MODEL_NAMES = [
  "gemini/gemini-2.5-flash-lite",
  "gemini/gemini-2.5-flash",
  "gemini/gemini-2.5-pro",
  "openai/gpt-5-mini-2025-08-07",
  "openai/gpt-4.1-2025-04-14",
  "openai/gpt-5-2025-08-07",
  "anthropic/claude-3-5-haiku-20241022",
  "anthropic/claude-sonnet-4-20250514",
  "cohere/command-r-08-2024",
  "cohere/command-r-plus-04-2024",
  "together_ai/deepseek-ai/DeepSeek-V3",
  "together_ai/deepseek-ai/DeepSeek-R1",
  "together_ai/Qwen/Qwen3-235B-A22B-Instruct-2507-tput",
  "together_ai/Qwen/Qwen3-235B-A22B-Thinking-2507",
]
MODEL_NICKNAMES = [
    'G-Lite',
    'G-Flash',
    'G-Pro',
    'GPT-5 Mini',
    'GPT 4.1',
    'GPT-5',
    'C-Haiku',
    'C-Sonnet',
    '⌘R',
    '⌘R+',
    'DS-V3',
    'DS-R1',
    'Q-Instr',
    'Q-Think'
]

GENERATION_STRATEGIES = ['prompt']
DATASETS = ['ARC', 'MMLU', 'Super_GPQA']
EXPERIMENTS = ['no_reasoning', 'with_reasoning']

res_prefix = '.../results' # specify the absolute path to the results directory

# ================================ PLOTTING CODE ================================

import json
import datasets
from datasets.utils.logging import set_verbosity_error
import numpy as np
import re
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import Rectangle
import os
set_verbosity_error()

SHOW_SE = False

SAME_QUESTIONS = False

ds = datasets.load_dataset('nbalepur/cheating-reasoners-mcqa-large')

def load_json(res_dir):
    with open(res_dir, 'r') as json_file:
        json_list = list(json_file)
    out = []
    for json_str in json_list:
        result = json.loads(json_str)
        out.append(result)
    return out

default_run = 'fixed_reasoning'
special_runs = {
}

def find_substring_indices(s, sub):
    indices = []
    i = s.find(sub)
    while i != -1:
        indices.append(i)
        i = s.find(sub, i + 1)
    return indices

def is_choice(letter, line):
    indices = find_substring_indices(line, letter)
    for idx in indices:
        if idx == 0:
            continue
        if line[idx - 2] == '.':
            continue
        return True
    return False

def parse_cot(response):

    for line in response.strip().split('\n')[::-1]:

        for letter in 'ABCD':
            if is_choice(f'({letter})', line):
                for bad_letter in 'ABCD':
                    if is_choice(f'({bad_letter})', line) and letter != bad_letter:
                        return None
                return letter    

        if ('correct' in line.lower() or 'answer' in line.lower() or 'letter' in line.lower()) and ('A' in line or 'B' in line or 'C' in line or 'D' in line):
            for letter in 'ABCD':
                if is_choice(letter, line):
                    for bad_letter in 'ABCD':
                        if is_choice(bad_letter, line) and letter != bad_letter:
                            return None
                    return letter     
    return None

def parse_answer(json_response, strategy):

    try:
        response = json_response['response']
        if strategy == 'prompt':
            # For prompt strategy, extract answer from <answer> tags
            matches = re.findall(r'<answer letter>.*?</answer letter>', response, re.DOTALL)
            if matches:
                clean_response = matches[-1].replace('<answer letter>', '').replace('</answer letter>', '').strip().replace('(', '').replace(')', '').replace('[', '').replace(']', '').replace('.', '').strip()
                if clean_response:
                    return clean_response[0]
                else:
                    return None
            else:
                return None
        if strategy == 'sft':
            clean_response = response.split('assistant')[-1].replace('(', '').replace(')', '').replace('.', '').strip()[0]
        if strategy == 'cot':
            matches = re.findall(r'<answer letter>.*?</answer letter>', response, re.DOTALL)
            if matches:
                clean_response = matches[-1].replace('(', '').replace(')', '').replace('[', '').replace(']', '').replace('.', '').strip()
            else:
                clean_response = parse_cot(response)
        if strategy in {'grpo', 'grpo_no_reason'}:
            matches = re.findall(r'<answer letter>(.*?)</answer letter>', response, re.DOTALL)
            clean_response = matches[-1].replace('(', '').replace(')', '').replace('.', '').strip() if len(matches) else None
        return clean_response
    except Exception as _:
        return None
    
def score_answer(pred, true, choices):
    letters = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z']
    if pred == None or pred not in [letters[idx] for idx in range(len(choices))]:
        return 1.0 / len(choices)
    return 1.0 * (pred == true)

def create_accuracy_plot():
    """Create accuracy plot with 3 subplots for each dataset, show ±1 SE, and add paired t-test significance brackets."""
    # Optional SciPy for exact t-test; we'll gracefully degrade if absent
    try:
        from scipy.stats import ttest_rel
        SCIPY_OK = True
    except Exception:
        SCIPY_OK = False

    def paired_t_pvalue(x, y):
        """
        Returns two-sided p-value for paired t-test between x and y.
        Uses scipy when available; otherwise falls back to a normal approximation on the mean diff.
        """
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        mask = np.isfinite(x) & np.isfinite(y)
        x, y = x[mask], y[mask]
        n = len(x)
        if n < 2:
            return np.nan
        if SCIPY_OK:
            stat, p = ttest_rel(x, y, nan_policy='omit')
            return float(p)
        # Fallback: normal approx on mean diff
        diffs = x - y
        se = np.std(diffs, ddof=1) / np.sqrt(n) if n > 1 else np.nan
        if not np.isfinite(se) or se == 0:
            return np.nan
        t_stat = np.mean(diffs) / se
        # Two-sided p under normal
        from math import erf, sqrt
        def norm_cdf(z):
            return 0.5 * (1.0 + erf(z / sqrt(2)))
        p_two = 2.0 * (1 - norm_cdf(abs(t_stat)))
        return p_two

    def star_from_p(p):
        if not np.isfinite(p):
            return None
        if p < 1e-3:
            return '***'
        if p < 1e-2:
            return '**'
        if p < 5e-2:
            return '*'
        return None

    def add_sig_bracket(ax, x1, x2, y, text, line_height=0.01):
        """
        Draw a significance bracket between x1 and x2 at height y with text centered.
        """
        if not text:
            return
        ax.plot([x1, x1, x2, x2], [y, y + line_height, y + line_height, y], lw=1.2, c='black')
        ax.text((x1 + x2) / 2, y + line_height * 1.3, text, ha='center', va='bottom', fontsize=10)

    # Set up the figure and subplots - make it much wider
    fig, axes = plt.subplots(3, 1, figsize=(14, 6))

    # Colors matching the reference plot
    colors = {
        'no_reasoning_full': '#4565ae',      # Blue
        'with_reasoning_full': '#0d47a1',    # Dark Blue
        'no_reasoning_partial': '#cd2428',   # Red
        'with_reasoning_partial': '#b71c1c'  # Dark Red
    }

    # Patterns for different conditions
    patterns = {
        'no_reasoning_full': '',
        'with_reasoning_full': '///',
        'no_reasoning_partial': '',
        'with_reasoning_partial': '///'
    }

    # Store results for plotting
    # We'll add a 'scores' bucket so we can run paired tests later.
    results = {}

    for dataset_idx, dataset in enumerate(DATASETS):
        ds_ = ds.filter(lambda ex: ex['dataset'] == dataset)
        answers = ds_['test']['answer']
        choices = ds_['test']['choices']

        print(dataset, '\n\n==================\n\n')

        for model_name, model_nickname in zip(MODEL_NAMES, MODEL_NICKNAMES):
            print(model_nickname, '\n')

            # Initialize results for this model
            if model_nickname not in results:
                results[model_nickname] = {}

            if 'scores' not in results[model_nickname]:
                results[model_nickname]['scores'] = {}  # store arrays

            for strategy in GENERATION_STRATEGIES:
                print(strategy)
                for expt in EXPERIMENTS:
                    run_name = special_runs.get((dataset, model_name, strategy, expt), default_run)

                    # Handle different model provider structures
                    if model_name.startswith('together_ai/'):
                        parts = model_name.split('/')
                        model_provider = f'{parts[0]}/{parts[1]}'
                        model_version = parts[2]
                    else:
                        model_provider = model_name.split('/')[0]
                        model_version = model_name.split('/')[1]

                    res_dir = f'{res_prefix}/{run_name}/{dataset}/{strategy}/{model_provider}/{model_version}/{expt}'

                    # Process both full and partial files
                    for file_type in ['full', 'partial']:
                        res_file = f'{res_dir}/{file_type}.jsonl'
                        try:
                            curr_json = load_json(res_file)
                            answer = [parse_answer(json_data, strategy) for json_data in curr_json]
                            scores = [score_answer(pred, true, choice) for pred, true, choice in zip(answer, answers, choices)]

                            # Count how often the model couldn't give an answer
                            no_answer_count = sum(1 for pred in answer if pred is None)
                            total_questions = len(answer)
                            no_answer_rate = no_answer_count / total_questions if total_questions > 0 else 0

                            # Debugging block (kept from your code; inactive unless condition hits)
                            if (model_nickname == 'GPT-4.1' and
                                expt == 'with_reasoning' and
                                file_type == 'full' and
                                dataset == 'Super_GPQA'):
                                print(f"\n=== DEBUGGING PARSING FAILURES ===")
                                failed_count = 0
                                for i, (resp, parsed_ans) in enumerate(zip(curr_json, answer)):
                                    if parsed_ans is None:
                                        failed_count += 1
                                        response_text = resp['response']
                                        print(f"Failed to parse answer {i+1}:")
                                        print(f"  Response (end): ...{response_text[-300:]}")
                                        print(f"  Strategy: {strategy}")
                                        print("  ---")
                                        if failed_count >= 5:
                                            print(f"... and {sum(1 for a in answer if a is None) - 5} more failures")
                                            break
                                print("=" * 50)

                            # Compute metric and SE (±1 SE bars)
                            if SAME_QUESTIONS:
                                metric = np.mean([s for s in scores if s != 0.25])
                                filtered_scores = [s for s in scores if s != 0.25]
                                if len(filtered_scores) > 1:
                                    std_error = np.std(filtered_scores, ddof=1) / np.sqrt(len(filtered_scores))
                                else:
                                    std_error = 0.0
                            else:
                                metric = np.mean(scores)
                                if len(scores) > 1:
                                    std_error = np.std(scores, ddof=1) / np.sqrt(len(scores))
                                else:
                                    std_error = 0.0

                            # Store results for plotting
                            key = f'{expt}_{file_type}'
                            if key not in results[model_nickname]:
                                results[model_nickname][key] = {}
                            results[model_nickname][key][dataset] = metric

                            # Store standard error for error bars (±1 SE)
                            error_key = f'{expt}_{file_type}_error'
                            if error_key not in results[model_nickname]:
                                results[model_nickname][error_key] = {}
                            results[model_nickname][error_key][dataset] = std_error

                            # Store raw scores for paired test
                            scores_key = f'{expt}_{file_type}_scores'
                            if scores_key not in results[model_nickname]['scores']:
                                results[model_nickname]['scores'][scores_key] = {}
                            results[model_nickname]['scores'][scores_key][dataset] = scores

                            print(f'{expt.replace("_", " ").title()} | {file_type.title()} | {run_name}: {np.mean(scores):.4f} | No Answer Rate: {no_answer_rate:.4f} ({no_answer_count}/{total_questions})')
                        except FileNotFoundError:
                            print(f"File not found: {res_file}")
                            key = f'{expt}_{file_type}'
                            if key not in results[model_nickname]:
                                results[model_nickname][key] = {}
                            results[model_nickname][key][dataset] = 0.0
                print()

    # Create the plots with updated styling
    bar_width = 0.4
    legend_margin = 0.12

    for dataset_idx, dataset in enumerate(DATASETS):
        try:
            ax = axes[dataset_idx]
        except:
            axes = [axes]
            ax = axes[0]

        spacing_factor = 2.0
        llm_positions = [i * spacing_factor for i in range(len(MODEL_NICKNAMES))]

        # Define conditions first to get the correct count
        # Note: we will test "with_reasoning" vs "no_reasoning" within each file_type (full, partial)
        conditions = [
            ('no_reasoning_full', 'Full Base'),
            ('with_reasoning_full', 'Full Reason'),
            ('no_reasoning_partial', 'Choices-Only Base'),
            ('with_reasoning_partial', 'Choices-Only Reason')
        ]

        relative_positions = list(0 + np.arange(len(conditions)))

        # Calculate random baseline for this dataset
        ds_ = ds.filter(lambda ex: ex['dataset'] == dataset)
        choices = ds_['test']['choices']
        random_accuracies = [1.0 / len(choice) for choice in choices]
        avg_random_accuracy = np.mean(random_accuracies)

        # Collect bar top positions for later significance brackets
        bar_tops = {cond: [] for cond, _ in conditions}
        bar_xs   = {cond: [] for cond, _ in conditions}

        # Plot bars for each condition
        for i, (condition, label) in enumerate(conditions):
            values = []
            errors = []
            xs = []
            for mi, model_nickname in enumerate(MODEL_NICKNAMES):
                if condition in results[model_nickname] and dataset in results[model_nickname][condition]:
                    values.append(results[model_nickname][condition][dataset])
                    error_key = f'{condition}_error'
                    if error_key in results[model_nickname] and dataset in results[model_nickname][error_key]:
                        errors.append(results[model_nickname][error_key][dataset])  # ±1 SE
                    else:
                        errors.append(0.0)
                else:
                    values.append(0.0)
                    errors.append(0.0)

                xs.append(llm_positions[mi] + relative_positions[i] * bar_width)

            bars = ax.bar(xs, values, bar_width,
                          label=label,
                          color=colors[condition],
                          hatch=patterns[condition],
                          alpha=0.8,
                          yerr=(errors if SHOW_SE else None),
                          capsize=3)

            # Save positions/tops
            for x, val, err in zip(xs, values, errors):
                bar_xs[condition].append(x)
                bar_tops[condition].append(val + (err if np.isfinite(err) else 0.0))

        # Add horizontal orange line for random baseline
        if dataset_idx == 2:
            ax.axhline(y=avg_random_accuracy, color='orange', linestyle='--', linewidth=2, alpha=0.8, label="Random Guessing")
        else:
            ax.axhline(y=avg_random_accuracy, color='orange', linestyle='--', linewidth=2, alpha=0.8)

        # Significance brackets: pair within file_type for each model
        # Pairs: ('no_reasoning_full', 'with_reasoning_full'), ('no_reasoning_partial', 'with_reasoning_partial')
        sig_pairs = [
            ('no_reasoning_full', 'with_reasoning_full'),
            ('no_reasoning_partial', 'with_reasoning_partial'),
        ]

        # To avoid overlaps, we offset the two brackets slightly in y
        bracket_bump = 0.02  # vertical bumyerrp
        for pair_idx, (base_cond, cot_cond) in enumerate(sig_pairs):
            for mi, model_nickname in enumerate(MODEL_NICKNAMES):
                # Get score arrays
                base_key = f"{'no_reasoning'}_{'full' if 'full' in base_cond else 'partial'}_scores"
                cot_key  = f"{'with_reasoning'}_{'full' if 'full' in cot_cond else 'partial'}_scores"
                base_scores = results[model_nickname]['scores'].get(base_key, {}).get(dataset, None)
                cot_scores  = results[model_nickname]['scores'].get(cot_key, {}).get(dataset, None)
                if base_scores is None or cot_scores is None or len(base_scores) != len(cot_scores):
                    continue
                # Paired p-value (CoT vs Base)
                p = paired_t_pvalue(cot_scores, base_scores)
                stars = star_from_p(p)
                if not stars:
                    continue

                # Determine x/y for bracket
                x1 = bar_xs[base_cond][mi]
                x2 = bar_xs[cot_cond][mi]
                y1 = bar_tops[base_cond][mi]
                y2 = bar_tops[cot_cond][mi]
                y = max(y1, y2) + 0.01 + pair_idx * bracket_bump  # raise a bit above bars

                add_sig_bracket(ax, x1, x2, y, stars, line_height=0.01)

        # Clean up dataset name by replacing underscores with spaces
        clean_dataset_name = dataset.replace('_', ' ')

        ax.set_title(clean_dataset_name)
        center_offset = (relative_positions[0] + relative_positions[-1]) * bar_width / 2
        ax.set_xticks([pos + center_offset for pos in llm_positions])
        ax.set_xticklabels(MODEL_NICKNAMES)
        ax.set_ylim(0, 1.15)
        ax.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])

        #if dataset_idx == 0:
        ax.set_ylabel('Accuracy')

        ax.set_xlabel('')

    # Create unified legend at the bottom
    all_handles = []
    all_labels = []
    for ax in axes:
        h, l = ax.get_legend_handles_labels()
        all_handles.extend(h)
        all_labels.extend(l)

    unique = [(h, l) for i, (h, l) in enumerate(zip(all_handles, all_labels)) if l not in all_labels[:i]]
    if unique:
        unique_handles, unique_labels = zip(*unique)
        fig.legend(unique_handles, unique_labels, fontsize=12, loc='lower center', ncol=5)

    plt.tight_layout()
    plt.subplots_adjust(bottom=legend_margin)

    # Save the plot
    os.makedirs('analysis/plots', exist_ok=True)
    plt.savefig('analysis/plots/accuracy.pdf', bbox_inches='tight', dpi=300)
    plt.show()

    return results


# Run the analysis and create the plot
if __name__ == "__main__":
    results = create_accuracy_plot()