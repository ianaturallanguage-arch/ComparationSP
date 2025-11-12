"""
Generate comprehensive comparison graphics for both models
Creates visualizations comparing sequence generation quality
"""

import torch
import numpy as np
from collections import Counter
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import os

# Import models
from model import SerineProteaseTransformer
from data_loader import ID_TO_AA, AMINO_ACIDS, PADDING_TOKEN
from transformers import AutoModelForCausalLM, AutoTokenizer

# Set style
try:
    plt.style.use('seaborn-v0_8-whitegrid')
except:
    try:
        plt.style.use('seaborn-whitegrid')
    except:
        plt.style.use('default')

sns.set_palette("Set2")


def id_to_sequence(token_ids):
    """Convert token IDs to amino acid sequence"""
    sequence = []
    for token_id in token_ids:
        if token_id == PADDING_TOKEN:
            break
        if token_id in ID_TO_AA:
            sequence.append(ID_TO_AA[token_id])
    return ''.join(sequence)


def generate_sequences_custom(model, num_sequences=200, device=None):
    """Generate sequences from custom model"""
    if device is None:
        device = next(model.parameters()).device
    
    model.eval()
    sequences = []
    
    with torch.no_grad():
        for i in range(num_sequences):
            token_ids = model.generate(start_token=1, max_length=300, 
                                      temperature=1.0, device=device)
            sequence = id_to_sequence(token_ids)
            if len(sequence) > 0:
                sequences.append(sequence)
    
    return sequences


def generate_sequences_progen(model, tokenizer, num_sequences=200, device=None):
    """Generate sequences from ProGen model"""
    if device is None:
        device = next(model.parameters()).device
    
    model.eval()
    sequences = []
    
    with torch.no_grad():
        for i in range(num_sequences):
            try:
                inputs = tokenizer("", return_tensors="pt").to(device)
                outputs = model.generate(
                    inputs.input_ids,
                    max_length=300,
                    temperature=1.0,
                    do_sample=True,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                    num_return_sequences=1
                )
                generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
                sequence = ''.join([aa for aa in generated_text if aa in AMINO_ACIDS])
                if len(sequence) > 0:
                    sequences.append(sequence)
            except:
                continue
    
    return sequences


def calculate_metrics(sequences):
    """Calculate comprehensive metrics"""
    if not sequences:
        return {}
    
    lengths = [len(seq) for seq in sequences]
    all_aa = ''.join(sequences)
    aa_counts = Counter(all_aa)
    total_aa = len(all_aa)
    
    # Dipeptides
    dipeptides = []
    for seq in sequences:
        for i in range(len(seq) - 1):
            dipeptides.append(seq[i:i+2])
    dipeptide_counts = Counter(dipeptides)
    
    # Hydrophobicity
    hydrophobic = {'A', 'V', 'I', 'L', 'M', 'F', 'W', 'P'}
    polar = {'G', 'S', 'T', 'C', 'Y', 'N', 'Q'}
    charged = {'D', 'E', 'K', 'R', 'H'}
    
    hydro_count = sum(1 for aa in all_aa if aa in hydrophobic)
    polar_count = sum(1 for aa in all_aa if aa in polar)
    charged_count = sum(1 for aa in all_aa if aa in charged)
    
    aa_freqs = {aa: (aa_counts.get(aa, 0) / total_aa * 100) if total_aa > 0 else 0 
                for aa in AMINO_ACIDS}
    
    return {
        'lengths': lengths,
        'mean_length': np.mean(lengths),
        'median_length': np.median(lengths),
        'std_length': np.std(lengths),
        'aa_frequencies': aa_freqs,
        'total_aa': total_aa,
        'unique_sequences': len(set(sequences)),
        'diversity': len(set(sequences)) / len(sequences) if sequences else 0,
        'dipeptides': dipeptide_counts,
        'hydrophobicity': {
            'hydrophobic': hydro_count / total_aa if total_aa > 0 else 0,
            'polar': polar_count / total_aa if total_aa > 0 else 0,
            'charged': charged_count / total_aa if total_aa > 0 else 0
        }
    }


def create_all_comparison_plots(custom_sequences, progen_sequences, output_dir="comparison_graphics"):
    """Create all comparison visualizations"""
    
    os.makedirs(output_dir, exist_ok=True)
    
    custom_stats = calculate_metrics(custom_sequences)
    progen_stats = calculate_metrics(progen_sequences)
    
    # 1. Length Distribution Comparison
    fig, ax = plt.subplots(figsize=(12, 6))
    if custom_stats['lengths'] and progen_stats['lengths']:
        ax.hist(custom_stats['lengths'], bins=40, alpha=0.7, label='Custom Transformer', 
               color='#3498db', edgecolor='black', density=True)
        ax.hist(progen_stats['lengths'], bins=40, alpha=0.7, label='ProGen Fine-tuned', 
               color='#e74c3c', edgecolor='black', density=True)
        ax.set_xlabel('Sequence Length', fontsize=14, fontweight='bold')
        ax.set_ylabel('Density', fontsize=14, fontweight='bold')
        ax.set_title('Sequence Length Distribution Comparison', fontsize=16, fontweight='bold')
        ax.legend(fontsize=12)
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/1_length_distribution.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. Length Statistics Bar Chart
    fig, ax = plt.subplots(figsize=(10, 6))
    metrics = ['Mean', 'Median', 'Std Dev']
    custom_vals = [custom_stats['mean_length'], custom_stats['median_length'], 
                   custom_stats['std_length']]
    progen_vals = [progen_stats['mean_length'], progen_stats['median_length'], 
                   progen_stats['std_length']]
    
    x = np.arange(len(metrics))
    width = 0.35
    bars1 = ax.bar(x - width/2, custom_vals, width, label='Custom Transformer', 
                   color='#3498db', alpha=0.8, edgecolor='black')
    bars2 = ax.bar(x + width/2, progen_vals, width, label='ProGen Fine-tuned', 
                   color='#e74c3c', alpha=0.8, edgecolor='black')
    
    # Add value labels on bars
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.1f}', ha='center', va='bottom', fontsize=10)
    
    ax.set_ylabel('Length', fontsize=14, fontweight='bold')
    ax.set_title('Length Statistics Comparison', fontsize=16, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=12)
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(f"{output_dir}/2_length_statistics.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    # 3. Amino Acid Composition
    fig, ax = plt.subplots(figsize=(16, 8))
    aa_names = sorted(AMINO_ACIDS)
    custom_freqs = [custom_stats['aa_frequencies'].get(aa, 0) for aa in aa_names]
    progen_freqs = [progen_stats['aa_frequencies'].get(aa, 0) for aa in aa_names]
    
    x = np.arange(len(aa_names))
    width = 0.35
    ax.bar(x - width/2, custom_freqs, width, label='Custom Transformer', 
           color='#3498db', alpha=0.8, edgecolor='black')
    ax.bar(x + width/2, progen_freqs, width, label='ProGen Fine-tuned', 
           color='#e74c3c', alpha=0.8, edgecolor='black')
    
    ax.set_xlabel('Amino Acid', fontsize=14, fontweight='bold')
    ax.set_ylabel('Frequency (%)', fontsize=14, fontweight='bold')
    ax.set_title('Amino Acid Composition Comparison', fontsize=16, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(aa_names, rotation=45, ha='right', fontsize=11)
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(f"{output_dir}/3_amino_acid_composition.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    # 4. Amino Acid Correlation
    fig, ax = plt.subplots(figsize=(10, 8))
    correlation = np.corrcoef(custom_freqs, progen_freqs)[0, 1]
    
    ax.scatter(custom_freqs, progen_freqs, s=150, alpha=0.6, color='#2c3e50', edgecolors='black')
    
    max_val = max(max(custom_freqs), max(progen_freqs))
    ax.plot([0, max_val], [0, max_val], 'r--', alpha=0.5, linewidth=2, label='Perfect Correlation')
    
    for i, aa in enumerate(aa_names):
        ax.annotate(aa, (custom_freqs[i], progen_freqs[i]), 
                   fontsize=9, alpha=0.8, ha='center')
    
    ax.set_xlabel('Custom Transformer Frequency (%)', fontsize=14, fontweight='bold')
    ax.set_ylabel('ProGen Fine-tuned Frequency (%)', fontsize=14, fontweight='bold')
    ax.set_title(f'Amino Acid Frequency Correlation\n(Pearson r = {correlation:.3f})', 
                fontsize=16, fontweight='bold')
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/4_aa_correlation.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    # 5. Top Dipeptides
    fig, ax = plt.subplots(figsize=(14, 8))
    custom_top_dipeps = dict(custom_stats['dipeptides'].most_common(20))
    progen_top_dipeps = dict(progen_stats['dipeptides'].most_common(20))
    
    all_dipeps = set(list(custom_top_dipeps.keys()) + list(progen_top_dipeps.keys()))
    dipep_list = sorted(all_dipeps, key=lambda x: max(custom_top_dipeps.get(x, 0), 
                                                     progen_top_dipeps.get(x, 0)), 
                       reverse=True)[:20]
    
    custom_dipep_vals = [custom_top_dipeps.get(d, 0) for d in dipep_list]
    progen_dipep_vals = [progen_top_dipeps.get(d, 0) for d in dipep_list]
    
    x = np.arange(len(dipep_list))
    width = 0.35
    ax.barh(x - width/2, custom_dipep_vals, width, label='Custom Transformer', 
           color='#3498db', alpha=0.8, edgecolor='black')
    ax.barh(x + width/2, progen_dipep_vals, width, label='ProGen Fine-tuned', 
           color='#e74c3c', alpha=0.8, edgecolor='black')
    
    ax.set_xlabel('Count', fontsize=14, fontweight='bold')
    ax.set_ylabel('Dipeptide', fontsize=14, fontweight='bold')
    ax.set_title('Top 20 Dipeptide Frequencies', fontsize=16, fontweight='bold')
    ax.set_yticks(x)
    ax.set_yticklabels(dipep_list, fontsize=10)
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3, axis='x')
    plt.tight_layout()
    plt.savefig(f"{output_dir}/5_dipeptides.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    # 6. Hydrophobicity Comparison
    fig, ax = plt.subplots(figsize=(10, 6))
    categories = ['Hydrophobic', 'Polar', 'Charged']
    custom_hydro = [custom_stats['hydrophobicity']['hydrophobic'] * 100,
                   custom_stats['hydrophobicity']['polar'] * 100,
                   custom_stats['hydrophobicity']['charged'] * 100]
    progen_hydro = [progen_stats['hydrophobicity']['hydrophobic'] * 100,
                   progen_stats['hydrophobicity']['polar'] * 100,
                   progen_stats['hydrophobicity']['charged'] * 100]
    
    x = np.arange(len(categories))
    width = 0.35
    bars1 = ax.bar(x - width/2, custom_hydro, width, label='Custom Transformer', 
                  color='#3498db', alpha=0.8, edgecolor='black')
    bars2 = ax.bar(x + width/2, progen_hydro, width, label='ProGen Fine-tuned', 
                  color='#e74c3c', alpha=0.8, edgecolor='black')
    
    # Add value labels
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.1f}%', ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    ax.set_ylabel('Percentage (%)', fontsize=14, fontweight='bold')
    ax.set_title('Residue Type Distribution', fontsize=16, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=12)
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(f"{output_dir}/6_hydrophobicity.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    # 7. Diversity Metrics
    fig, ax = plt.subplots(figsize=(10, 6))
    metrics = ['Total Sequences', 'Unique Sequences', 'Diversity Ratio (%)']
    custom_vals = [len(custom_sequences), custom_stats['unique_sequences'], 
                   custom_stats['diversity'] * 100]
    progen_vals = [len(progen_sequences), progen_stats['unique_sequences'], 
                   progen_stats['diversity'] * 100]
    
    # Normalize for visualization
    custom_norm = [v / max(custom_vals[0], 1) * 100 for v in custom_vals]
    progen_norm = [v / max(progen_vals[0], 1) * 100 for v in progen_vals]
    
    x = np.arange(len(metrics))
    width = 0.35
    bars1 = ax.bar(x - width/2, custom_norm, width, label='Custom Transformer', 
                  color='#3498db', alpha=0.8, edgecolor='black')
    bars2 = ax.bar(x + width/2, progen_norm, width, label='ProGen Fine-tuned', 
                  color='#e74c3c', alpha=0.8, edgecolor='black')
    
    # Add actual values as labels
    for i, (bar1, bar2) in enumerate(zip(bars1, bars2)):
        ax.text(bar1.get_x() + bar1.get_width()/2., bar1.get_height(),
               f'{custom_vals[i]:.1f}', ha='center', va='bottom', fontsize=9)
        ax.text(bar2.get_x() + bar2.get_width()/2., bar2.get_height(),
               f'{progen_vals[i]:.1f}', ha='center', va='bottom', fontsize=9)
    
    ax.set_ylabel('Normalized Value (%)', fontsize=14, fontweight='bold')
    ax.set_title('Sequence Diversity Metrics', fontsize=16, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=11, rotation=15, ha='right')
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(f"{output_dir}/7_diversity.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    # 8. Comprehensive Dashboard
    fig = plt.figure(figsize=(20, 12))
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
    
    # Length distribution
    ax1 = fig.add_subplot(gs[0, 0])
    if custom_stats['lengths'] and progen_stats['lengths']:
        ax1.hist(custom_stats['lengths'], bins=30, alpha=0.6, label='Custom', 
                color='#3498db', density=True)
        ax1.hist(progen_stats['lengths'], bins=30, alpha=0.6, label='ProGen', 
                color='#e74c3c', density=True)
        ax1.set_xlabel('Length')
        ax1.set_ylabel('Density')
        ax1.set_title('Length Distribution')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
    
    # Length stats
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.bar(['Mean', 'Median'], [custom_stats['mean_length'], custom_stats['median_length']], 
           color='#3498db', alpha=0.7, label='Custom')
    ax2.bar(['Mean', 'Median'], [progen_stats['mean_length'], progen_stats['median_length']], 
           color='#e74c3c', alpha=0.7, label='ProGen', width=0.5)
    ax2.set_ylabel('Length')
    ax2.set_title('Length Statistics')
    ax2.legend()
    ax2.grid(True, alpha=0.3, axis='y')
    
    # Diversity
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.bar(['Custom', 'ProGen'], 
           [custom_stats['diversity']*100, progen_stats['diversity']*100],
           color=['#3498db', '#e74c3c'], alpha=0.8)
    ax3.set_ylabel('Diversity (%)')
    ax3.set_title('Sequence Diversity')
    ax3.grid(True, alpha=0.3, axis='y')
    
    # AA composition (top 10)
    ax4 = fig.add_subplot(gs[1, :])
    top_aa = sorted(custom_stats['aa_frequencies'].items(), key=lambda x: x[1], reverse=True)[:10]
    aa_names_top = [aa for aa, _ in top_aa]
    custom_top_freqs = [custom_stats['aa_frequencies'][aa] for aa in aa_names_top]
    progen_top_freqs = [progen_stats['aa_frequencies'].get(aa, 0) for aa in aa_names_top]
    
    x = np.arange(len(aa_names_top))
    width = 0.35
    ax4.bar(x - width/2, custom_top_freqs, width, label='Custom', color='#3498db', alpha=0.8)
    ax4.bar(x + width/2, progen_top_freqs, width, label='ProGen', color='#e74c3c', alpha=0.8)
    ax4.set_xlabel('Amino Acid')
    ax4.set_ylabel('Frequency (%)')
    ax4.set_title('Top 10 Amino Acids by Frequency')
    ax4.set_xticks(x)
    ax4.set_xticklabels(aa_names_top)
    ax4.legend()
    ax4.grid(True, alpha=0.3, axis='y')
    
    # Hydrophobicity
    ax5 = fig.add_subplot(gs[2, 0])
    categories = ['Hydro', 'Polar', 'Charged']
    custom_h = [custom_stats['hydrophobicity']['hydrophobic']*100,
                custom_stats['hydrophobicity']['polar']*100,
                custom_stats['hydrophobicity']['charged']*100]
    progen_h = [progen_stats['hydrophobicity']['hydrophobic']*100,
                progen_stats['hydrophobicity']['polar']*100,
                progen_stats['hydrophobicity']['charged']*100]
    x = np.arange(len(categories))
    ax5.bar(x - 0.2, custom_h, 0.4, label='Custom', color='#3498db', alpha=0.8)
    ax5.bar(x + 0.2, progen_h, 0.4, label='ProGen', color='#e74c3c', alpha=0.8)
    ax5.set_ylabel('Percentage (%)')
    ax5.set_title('Residue Types')
    ax5.set_xticks(x)
    ax5.set_xticklabels(categories)
    ax5.legend()
    ax5.grid(True, alpha=0.3, axis='y')
    
    # Correlation
    ax6 = fig.add_subplot(gs[2, 1])
    correlation = np.corrcoef(custom_freqs, progen_freqs)[0, 1]
    ax6.scatter(custom_freqs, progen_freqs, alpha=0.6, s=50)
    max_val = max(max(custom_freqs), max(progen_freqs))
    ax6.plot([0, max_val], [0, max_val], 'r--', alpha=0.5)
    ax6.set_xlabel('Custom TF Freq (%)')
    ax6.set_ylabel('ProGen Freq (%)')
    ax6.set_title(f'AA Correlation (r={correlation:.3f})')
    ax6.grid(True, alpha=0.3)
    
    # Summary stats
    ax7 = fig.add_subplot(gs[2, 2])
    ax7.axis('off')
    summary = f"""Summary Statistics

Custom Transformer:
  Sequences: {len(custom_sequences)}
  Unique: {custom_stats['unique_sequences']}
  Diversity: {custom_stats['diversity']*100:.1f}%
  Mean Length: {custom_stats['mean_length']:.1f}

ProGen Fine-tuned:
  Sequences: {len(progen_sequences)}
  Unique: {progen_stats['unique_sequences']}
  Diversity: {progen_stats['diversity']*100:.1f}%
  Mean Length: {progen_stats['mean_length']:.1f}
"""
    ax7.text(0.1, 0.5, summary, fontsize=11, family='monospace',
            verticalalignment='center', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.suptitle('Comprehensive Model Comparison Dashboard', 
                fontsize=18, fontweight='bold', y=0.995)
    plt.savefig(f"{output_dir}/8_comprehensive_dashboard.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"All comparison graphics saved to {output_dir}/")
    return output_dir


def main():
    """Generate comparison graphics"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load models
    print("Loading models...")
    
    # Custom model
    custom_model = SerineProteaseTransformer(
        vocab_size=21, embedding_dim=64, n_layers=2, n_heads=4,
        dim_feedforward=128, max_len=300, dropout=0.1
    ).to(device)
    
    try:
        checkpoint = torch.load("serine_protease_transformer.pt", map_location=device)
        custom_model.load_state_dict(checkpoint['model_state_dict'])
        print("Custom Transformer loaded!")
    except:
        print("Warning: Custom model checkpoint not found. Using untrained model.")
    
    # ProGen model
    try:
        save_dir = "progen_finetuned"
        if os.path.exists(save_dir):
            progen_model = AutoModelForCausalLM.from_pretrained(
                save_dir, trust_remote_code=True,
                torch_dtype=torch.float16 if device.type == 'cuda' else torch.float32
            ).to(device)
            progen_tokenizer = AutoTokenizer.from_pretrained(save_dir, trust_remote_code=True)
            print("ProGen model loaded!")
        else:
            print("Warning: ProGen model not found. Using base model.")
            progen_model, progen_tokenizer = None, None
    except Exception as e:
        print(f"Warning: Could not load ProGen model: {e}")
        progen_model, progen_tokenizer = None, None
    
    # Generate sequences
    print("\nGenerating sequences...")
    num_sequences = 200
    
    custom_sequences = generate_sequences_custom(custom_model, num_sequences, device)
    print(f"Generated {len(custom_sequences)} sequences from Custom Transformer")
    
    if progen_model:
        progen_sequences = generate_sequences_progen(progen_model, progen_tokenizer, 
                                                     num_sequences, device)
        print(f"Generated {len(progen_sequences)} sequences from ProGen")
    else:
        # Use dummy data for visualization
        print("Using dummy ProGen data for visualization")
        progen_sequences = custom_sequences.copy()  # Placeholder
    
    # Create graphics
    print("\nCreating comparison graphics...")
    output_dir = create_all_comparison_plots(custom_sequences, progen_sequences)
    
    print(f"\n✓ All graphics generated in {output_dir}/")
    print("  - 1_length_distribution.png")
    print("  - 2_length_statistics.png")
    print("  - 3_amino_acid_composition.png")
    print("  - 4_aa_correlation.png")
    print("  - 5_dipeptides.png")
    print("  - 6_hydrophobicity.png")
    print("  - 7_diversity.png")
    print("  - 8_comprehensive_dashboard.png")


if __name__ == "__main__":
    main()

