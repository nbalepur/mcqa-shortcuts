# ================================ PARAMS ================================

MODEL_NAMES = [
  "gemini/gemini-2.5-flash",
  "openai/gpt-5-mini-2025-08-07",
  "anthropic/claude-sonnet-4-20250514",
]
MODEL_NICKNAMES = [
    'G-Flash',
    'GPT-5 Mini',
    'C-Sonnet',
]
GENERATION_STRATEGIES = ['prompt']
DATASETS = ['ARC', 'MMLU', 'Super_GPQA']
EXPERIMENTS = ['no_reasoning', 'low_reasoning', 'with_reasoning', 'high_reasoning']
EXPERIMENT_LABELS = ['None', 'Low', 'Medium', 'High']

res_prefix = '.../results' # specify the absolute path to the results directory

# ================================ PLOTTING CODE ================================

import json
import datasets
from datasets.utils.logging import set_verbosity_error
import numpy as np
import re
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, NullFormatter
from matplotlib.ticker import LogFormatter, FuncFormatter
import matplotlib.patches as patches
from matplotlib.patches import Rectangle
import tiktoken
import os
set_verbosity_error()

SAME_QUESTIONS = False
SHOW_SE = True
CI_LEVEL = 0.95
encoding = tiktoken.encoding_for_model('gpt-5-mini')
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

def extract_reasoning_length(json_response):
    """Extract reasoning trace length from response, split by whitespace."""
    try:
        if 'reasoning_trace' in json_response:
            reasoning_trace = json_response['reasoning_trace']
            if 'nishant' in reasoning_trace:
                c = int(reasoning_trace.split('Reasoning tokens: ')[-1].strip())
            if reasoning_trace:
                c = np.log(len(encoding.encode(reasoning_trace)))
        return 0 if c == 0 else np.log(c)
    except Exception:
        return 0

def create_accuracy_plot():
    """Create single plots per dataset with Accuracy (y) vs Reasoning tokens (x).

    - One figure per dataset
    - Different models are different colors
    - Points for Low/Medium/High are circle markers with 'L', 'M', 'H' labels
    - Dotted lines connect a model's points across reasoning lengths
    - Optional ±1 SE shown on both axes when available
    - Random baseline accuracy shown as horizontal dashed line
    """
    # Optional SciPy for exact t-test and t critical; we'll gracefully degrade if absent
    try:
        from scipy.stats import ttest_rel, t as student_t, norm as normal_dist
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

    # Colors for different models
    colors = {
        'G-Flash': '#4565ae',      # Blue
        'GPT-5 Mini': '#cd2428',   # Red
        'C-Sonnet': '#2e7d32'      # Green
    }
    # Colors for datasets (used when plotting a single model across datasets)
    # ARC -> Red, MMLU -> Green, Super_GPQA -> Blue
    dataset_colors = {
        'ARC': '#cd2428',          # Red
        'Super_GPQA': '#2e7d32',         # Green
        'MMLU': '#4565ae',   # Blue
    }

    # Store results for plotting
    results = {}

    # Initialize results structure - organize by dataset, then model, then experiment
    for dataset in DATASETS:
        if dataset not in results:
            results[dataset] = {}
        for model_nickname in MODEL_NICKNAMES:
            if model_nickname not in results[dataset]:
                results[dataset][model_nickname] = {}
            for expt in EXPERIMENTS:
                if expt not in results[dataset][model_nickname]:
                    results[dataset][model_nickname][expt] = {}
                results[dataset][model_nickname][expt]['accuracy'] = 0.0
                results[dataset][model_nickname][expt]['accuracy_error'] = 0.0
                results[dataset][model_nickname][expt]['reasoning_length'] = 0.0
                results[dataset][model_nickname][expt]['reasoning_length_error'] = 0.0

    for dataset_idx, dataset in enumerate(DATASETS):
        ds_ = ds.filter(lambda ex: ex['dataset'] == dataset)
        answers = ds_['test']['answer']
        choices = ds_['test']['choices']

        print(dataset, '\n\n==================\n\n')

        for model_name, model_nickname in zip(MODEL_NAMES, MODEL_NICKNAMES):
            print(f'{model_nickname}:')
            
            for expt in EXPERIMENTS:
                print(f'  {expt.replace("_", " ").title()}:')
                
                for strategy in GENERATION_STRATEGIES:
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

                    # Process partial files only (since we're focusing on strategies)
                    res_file = f'{res_dir}/partial.jsonl'
                    try:
                        curr_json = load_json(res_file)
                        answer = [parse_answer(json_data, strategy) for json_data in curr_json]
                        scores = [score_answer(pred, true, choice) for pred, true, choice in zip(answer, answers, choices)]
                        reasoning_lengths = [extract_reasoning_length(json_data) for json_data in curr_json]

                        # Count how often the model couldn't give an answer
                        no_answer_count = sum(1 for pred in answer if pred is None)
                        total_questions = len(answer)
                        no_answer_rate = no_answer_count / total_questions if total_questions > 0 else 0

                        # Compute metrics and CI half-widths
                        accuracy_metric = np.mean(scores)
                        n_acc = len(scores)
                        if n_acc > 1:
                            se_acc = np.std(scores, ddof=1) / np.sqrt(n_acc)
                            # two-sided quantile
                            q = 1.0 - (1.0 - CI_LEVEL) / 2.0
                            if SCIPY_OK:
                                try:
                                    tcrit_acc = float(student_t.ppf(q, df=n_acc - 1))
                                except Exception:
                                    # normal fallback
                                    try:
                                        zcrit = float(normal_dist.ppf(q))
                                    except Exception:
                                        z_lookup = {0.90: 1.6449, 0.95: 1.96, 0.99: 2.5758}
                                        zcrit = z_lookup.get(round(CI_LEVEL, 2), 1.96)
                                    tcrit_acc = zcrit
                            else:
                                # normal fallback without scipy
                                z_lookup = {0.90: 1.6449, 0.95: 1.96, 0.99: 2.5758}
                                tcrit_acc = z_lookup.get(round(CI_LEVEL, 2), 1.96)
                            accuracy_error = se_acc * tcrit_acc
                        else:
                            accuracy_error = 0.0

                        reasoning_metric = np.mean(reasoning_lengths)
                        n_len = len(reasoning_lengths)
                        if n_len > 1:
                            se_len = np.std(reasoning_lengths, ddof=1) / np.sqrt(n_len)
                            # two-sided quantile
                            q = 1.0 - (1.0 - CI_LEVEL) / 2.0
                            if SCIPY_OK:
                                try:
                                    tcrit_len = float(student_t.ppf(q, df=n_len - 1))
                                except Exception:
                                    try:
                                        zcrit = float(normal_dist.ppf(q))
                                    except Exception:
                                        z_lookup = {0.90: 1.6449, 0.95: 1.96, 0.99: 2.5758}
                                        zcrit = z_lookup.get(round(CI_LEVEL, 2), 1.96)
                                    tcrit_len = zcrit
                            else:
                                z_lookup = {0.90: 1.6449, 0.95: 1.96, 0.99: 2.5758}
                                tcrit_len = z_lookup.get(round(CI_LEVEL, 2), 1.96)
                            reasoning_error = se_len * tcrit_len
                        else:
                            reasoning_error = 0.0

                        # Store results for this model and experiment
                        results[dataset][model_nickname][expt]['accuracy'] = accuracy_metric
                        results[dataset][model_nickname][expt]['accuracy_error'] = accuracy_error
                        results[dataset][model_nickname][expt]['reasoning_length'] = reasoning_metric
                        results[dataset][model_nickname][expt]['reasoning_length_error'] = reasoning_error

                        print(f'    {strategy}: Accuracy={accuracy_metric:.4f}±{accuracy_error:.4f} ({int(CI_LEVEL*100)}% CI), Reasoning Length={reasoning_metric:.1f}±{reasoning_error:.1f} ({int(CI_LEVEL*100)}% CI), No Answer Rate={no_answer_rate:.4f}')
                        
                    except FileNotFoundError:
                        print(f"    File not found: {res_file}")
            print()

    # Print percent gains Low -> High for accuracy and reasoning length
    def percent_gain(low_value, high_value):
        if low_value is None or not np.isfinite(low_value) or low_value == 0:
            return np.nan
        return (high_value - low_value) / low_value * 100.0

    print('\nSUMMARY: Low -> High percent gains (per dataset/model)')
    for dataset in DATASETS:
        acc_gains = []
        len_gains = []
        print(f"\n{dataset}:")
        for model_nickname in MODEL_NICKNAMES:
            low_acc = results[dataset][model_nickname]['low_reasoning']['accuracy']
            high_acc = results[dataset][model_nickname]['high_reasoning']['accuracy']
            low_len = results[dataset][model_nickname]['low_reasoning']['reasoning_length']
            high_len = results[dataset][model_nickname]['high_reasoning']['reasoning_length']

            acc_gain = percent_gain(low_acc, high_acc)
            len_gain = percent_gain(low_len, high_len)
            acc_gains.append(acc_gain)
            len_gains.append(len_gain)

            acc_str = f"{acc_gain:.1f}%" if np.isfinite(acc_gain) else "NA"
            len_str = f"{len_gain:.1f}%" if np.isfinite(len_gain) else "NA"
            print(f"  {model_nickname}: Accuracy Δ% = {acc_str}, Reasoning Length Δ% = {len_str}")

        # Dataset-level averages across models (ignoring NaNs)
        acc_avg = np.nanmean(acc_gains) if len(acc_gains) else np.nan
        len_avg = np.nanmean(len_gains) if len(len_gains) else np.nan
        acc_avg_str = f"{acc_avg:.1f}%" if np.isfinite(acc_avg) else "NA"
        len_avg_str = f"{len_avg:.1f}%" if np.isfinite(len_avg) else "NA"
        print(f"  Avg across models: Accuracy Δ% = {acc_avg_str}, Reasoning Length Δ% = {len_avg_str}")

    # Single plot: GPT-5 Mini across all datasets
    fig, ax = plt.subplots(1, 1, figsize=(5, 2.25))

    legend_handles = []
    legend_labels = []

    for dataset in DATASETS:
        # Data for Claude Sonnet only
        model_nickname = 'GPT-5 Mini'
        x_vals = []            # reasoning tokens
        y_vals = []            # accuracy
        x_errs = []            # 95% CI half-width for reasoning tokens
        y_errs = []            # 95% CI half-width for accuracy
        lbls = []              # 'L','M','H'

        for expt, expt_label in zip(EXPERIMENTS, EXPERIMENT_LABELS):
            res = results[dataset][model_nickname].get(expt, None)
            if res is None:
                continue
            # Special handling for "no_reasoning" - place at small positive value since log(0) = -inf
            if expt == 'no_reasoning':
                x_vals.append(0)  # Small positive value for log scale
                y_vals.append(res['accuracy'])
                x_errs.append(0)  # No x error for no-reasoning points
                y_errs.append(res['accuracy_error'])
                lbls.append(expt_label[0])
            else:
                x_vals.append(res['reasoning_length'])
                y_vals.append(res['accuracy'])
                x_errs.append(res['reasoning_length_error'])
                y_errs.append(res['accuracy_error'])
                lbls.append(expt_label[0])

        # Sort by x
        if len(x_vals) > 1:
            order = np.argsort(np.array(x_vals))
            x_vals = [x_vals[i] for i in order]
            y_vals = [y_vals[i] for i in order]
            x_errs = [x_errs[i] for i in order]
            y_errs = [y_errs[i] for i in order]
            lbls = [lbls[i] for i in order]

        color = dataset_colors.get(dataset, '#555555')

        # Dotted connector
        ax.plot(
            x_vals,
            y_vals,
            linestyle=':',
            linewidth=2,
            color=color,
            alpha=0.35,
            label=dataset.replace('_', ' '),
        )

        # Filled markers with white L/M/H
        ax.scatter(
            x_vals,
            y_vals,
            s=70,
            facecolors=color,
            edgecolors=color,
            linewidths=2,
            zorder=3,
        )
        for xi, yi, ch in zip(x_vals, y_vals, lbls):
            ax.text(xi, yi, ch, ha='center', va='center', fontsize=9, weight='bold', color='white')

        # Optional 95% CI on both axes (horizontal for reasoning, vertical for accuracy)
        if SHOW_SE and len(x_vals) > 0:
            ax.errorbar(
                x_vals,
                y_vals,
                xerr=x_errs,
                yerr=y_errs,
                fmt='none',
                ecolor=color,
                elinewidth=1.6,
                capsize=3,
                alpha=0.95,
            )

    # Axis labels and ticks
    # ax.set_title('GPT-5 Mini Partial-Input Accuracy vs Reasoning Length')
    ax.set_xlabel('Log(Reasoning Token Count)')
    ax.set_ylabel('Choices-Only Accuracy')
    ax.set_ylim(0.2, 0.6)
    # ax.set_xlim(0.05, 2.0)
    #ax.set_xscale('log')
    
    # Custom x-axis tick labels to show "None" instead of 0.05
    ax.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0])
    ax.set_xticklabels(['-∞', '0.25', '0.5', '0.75', '1.0', '1.25', '1.5', '1.75', '2.0'])
    
    ax.grid(True, alpha=0.3)

    # Legend (datasets) - create custom legend with solid colors
    legend_elements = []
    for dataset in DATASETS:
        color = dataset_colors.get(dataset, '#555555')
        legend_elements.append(plt.Line2D([0], [0], marker='o', color='w', 
                                        markerfacecolor=color, markeredgecolor=color, 
                                        markersize=8, label=dataset.replace('_', ' ')))
    
    plt.tight_layout()
    fig.subplots_adjust(bottom=0.25)
    fig.legend(handles=legend_elements, fontsize=10, loc='lower center', ncol=3, 
               bbox_to_anchor=(0.5, -0.09))
    os.makedirs('analysis/plots', exist_ok=True)
    out_path = 'analysis/plots/reasoning_length.pdf'
    plt.savefig(out_path, bbox_inches='tight', dpi=300)
    plt.show()

    return results


# Run the analysis and create the plot
if __name__ == "__main__":
    results = create_accuracy_plot()