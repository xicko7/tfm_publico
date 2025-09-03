import re
import os
import matplotlib.ticker as mticker
import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CPU_DIR = os.path.join(BASE_DIR, 'cpu')
GPU_DIR = os.path.join(BASE_DIR, 'gpu')
ANALYSIS_DIR = os.path.join(BASE_DIR, 'analysis')
os.makedirs(ANALYSIS_DIR, exist_ok=True)

def extract_metrics(json_path, device, model_folder):
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    results = data.get('results_dict', {})
    speed = data.get('speed', {})
    model_info = data.get('model_info', [None, None, None, None])
    # Extraer tamaño de imagen del nombre del modelo (ej: seg-n-1024 -> 1024)
    img_size = None
    match = re.search(r'(\d{3,4})$', model_folder)
    if match:
        img_size = int(match.group(1))
    else:
        img_size = model_info[0]
    summary = data.get('summary', [])
    # Extraer métricas de todas las clases
    metrics_by_class = {x.get('Class'): x for x in summary}
    player_metrics = metrics_by_class.get('player', {})
    goal_metrics = metrics_by_class.get('goal', {})
    ball_metrics = metrics_by_class.get('sportsball', {})
    court_metrics = metrics_by_class.get('futsalcourt', {})
    return {
        'device': device,
        'model': model_folder,
        'params': model_info[1],
        'img_size': img_size,
        'inference_time': speed.get('inference'),
        # Player
        'Box-P_player': player_metrics.get('Box-P'),
        'Box-R_player': player_metrics.get('Box-R'),
        'Box-F1_player': player_metrics.get('Box-F1'),
        'mAP50_player': player_metrics.get('mAP50'),
        'mAP50-95_player': player_metrics.get('mAP50-95'),
        'Mask-P_player': player_metrics.get('Mask-P'),
        'Mask-R_player': player_metrics.get('Mask-R'),
        'Mask-F1_player': player_metrics.get('Mask-F1'),
        # Goal
        'Box-P_goal': goal_metrics.get('Box-P'),
        'Box-R_goal': goal_metrics.get('Box-R'),
        'Box-F1_goal': goal_metrics.get('Box-F1'),
        'mAP50_goal': goal_metrics.get('mAP50'),
        'mAP50-95_goal': goal_metrics.get('mAP50-95'),
        'Mask-P_goal': goal_metrics.get('Mask-P'),
        'Mask-R_goal': goal_metrics.get('Mask-R'),
        'Mask-F1_goal': goal_metrics.get('Mask-F1'),
        # Ball
        'Box-P_ball': ball_metrics.get('Box-P'),
        'Box-R_ball': ball_metrics.get('Box-R'),
        'Box-F1_ball': ball_metrics.get('Box-F1'),
        'mAP50_ball': ball_metrics.get('mAP50'),
        'mAP50-95_ball': ball_metrics.get('mAP50-95'),
        'Mask-P_ball': ball_metrics.get('Mask-P'),
        'Mask-R_ball': ball_metrics.get('Mask-R'),
        'Mask-F1_ball': ball_metrics.get('Mask-F1'),
        # Court
        'Box-P_court': court_metrics.get('Box-P'),
        'Box-R_court': court_metrics.get('Box-R'),
        'Box-F1_court': court_metrics.get('Box-F1'),
        'mAP50_court': court_metrics.get('mAP50'),
        'mAP50-95_court': court_metrics.get('mAP50-95'),
        'Mask-P_court': court_metrics.get('Mask-P'),
        'Mask-R_court': court_metrics.get('Mask-R'),
        'Mask-F1_court': court_metrics.get('Mask-F1'),
        # Global
        'precision_B': results.get('metrics/precision(B)'),
        'recall_B': results.get('metrics/recall(B)'),
        'mAP50_B': results.get('metrics/mAP50(B)'),
        'mAP50-95_B': results.get('metrics/mAP50-95(B)'),
        'precision_M': results.get('metrics/precision(M)'),
        'recall_M': results.get('metrics/recall(M)'),
        'mAP50_M': results.get('metrics/mAP50(M)'),
        'mAP50-95_M': results.get('metrics/mAP50-95(M)'),
        'fitness': results.get('fitness'),
    }

def collect_all_metrics():
    rows = []
    for device, base in [('cpu', CPU_DIR), ('gpu', GPU_DIR)]:
        if not os.path.isdir(base):
            continue
        for model_folder in os.listdir(base):
            model_path = os.path.join(base, model_folder)
            if not os.path.isdir(model_path):
                continue
            if '.ipynb_checkpoints' in model_path:
                continue
            for file in os.listdir(model_path):
                if file.endswith('.json') and not file.startswith('.'):
                    json_path = os.path.join(model_path, file)
                    row = extract_metrics(json_path, device, model_folder)
                    rows.append(row)
    return pd.DataFrame(rows)


# Nueva función: barras agrupadas para métricas de máscara o boxes

def plot_grouped_metrics_per_class(df, class_name, mask_metrics, box_metrics, filename_prefix):
    # Para cada tipo (mask, box), genera una gráfica con todas las métricas para esa clase
    # Ordenar modelos por número de parámetros (de menor a mayor)
    model_param_pairs = df[['model', 'params']].drop_duplicates().sort_values('params')
    models = model_param_pairs['model'].tolist()
    # Unificar box y mask en una sola gráfica para la clase
    records = []
    # Métricas por clase (mask y box)
    mask_labels = ['Precisión', 'Recall', 'F1']
    mask_metrics = ['Mask-P', 'Mask-R', 'Mask-F1']
    box_labels = ['Precisión', 'Recall', 'F1', 'mAP50', 'mAP95']
    box_metrics = ['Box-P', 'Box-R', 'Box-F1', 'mAP50', 'mAP50-95']
    for metric, label in zip(mask_metrics, mask_labels):
        col = f'{metric}_{class_name}'
        if col in df.columns:
            for model in models:
                val = df[df['model']==model][col].values
                if len(val) > 0:
                    records.append({'Métrica': f'Mask {label}', 'Modelo': model, 'Valor': val[0]})
    for metric, label in zip(box_metrics, box_labels):
        col = f'{metric}_{class_name}'
        if col in df.columns:
            for model in models:
                val = df[df['model']==model][col].values
                if len(val) > 0:
                    records.append({'Métrica': f'Box {label}', 'Modelo': model, 'Valor': val[0]})
    df_plot = pd.DataFrame(records)
    plt.figure(figsize=(12,6))
    ax = sns.barplot(data=df_plot, x='Métrica', y='Valor', hue='Modelo')
    ax.grid(True, axis='y', linestyle='--', alpha=0.6)
    plt.title(f'Métricas Box y Mask para {class_name}')
    plt.ylabel('Valor')
    plt.xlabel('Métrica')
    plt.tight_layout()
    plt.savefig(os.path.join(ANALYSIS_DIR, f'{filename_prefix}_box_mask_{class_name}.png'))
    plt.close()

def plot_grouped_metrics_general(df, mask_metrics, box_metrics, classes, filename_prefix):
    # General: para cada métrica, agrupa todas las clases y modelos
    # Ordenar modelos por número de parámetros (de menor a mayor)
    model_param_pairs = df[['model', 'params']].drop_duplicates().sort_values('params')
    models = model_param_pairs['model'].tolist()
    # Máscara
    records = []
    for metric in mask_metrics:
        # Unificar box y mask en una sola gráfica general
        records = []
        # Métricas globales (solo del bloque results_dict)
        global_labels = ['Precisión Mask', 'Recall Mask', 'mAP50 Mask', 'mAP95 Mask', 'Precisión Box', 'Recall Box', 'mAP50 Box', 'mAP95 Box', 'Fitness']
        global_metrics = ['precision_M', 'recall_M', 'mAP50_M', 'mAP50-95_M', 'precision_B', 'recall_B', 'mAP50_B', 'mAP50-95_B', 'fitness']
        for metric, label in zip(global_metrics, global_labels):
            if metric in df.columns:
                for model in models:
                    val = df[df['model']==model][metric].values
                    if len(val) > 0:
                        records.append({'Métrica': label, 'Modelo': model, 'Valor': val[0]})
        df_plot = pd.DataFrame(records)
        if not df_plot.empty and 'Métrica' in df_plot.columns:
            plt.figure(figsize=(16,7))
            ax = sns.barplot(data=df_plot, x='Métrica', y='Valor', hue='Modelo', errorbar=None)
            ax.grid(True, axis='y', linestyle='--', alpha=0.6)
            plt.title('Métricas Box y Mask (todas las clases)')
            plt.ylabel('Valor')
            plt.xlabel('Métrica')
            plt.tight_layout()
            plt.savefig(os.path.join(ANALYSIS_DIR, f'{filename_prefix}_box_mask_general.png'))
            plt.close()
        else:
            print(f'[AVISO] No hay datos para la gráfica general de box y mask.')

def plot_scatter(df, x, y, title, filename, hue='model', style='device', ylabel=None, xlabel=None):
    plt.figure(figsize=(10,6))
    ax = sns.scatterplot(data=df, x=x, y=y, hue=hue, style=style, s=120)
    ax.grid(True, axis='y', linestyle='--', alpha=0.6)
    plt.title(title)
    plt.ylabel(ylabel or y)
    plt.xlabel(xlabel or x)
    plt.tight_layout()
    plt.savefig(os.path.join(ANALYSIS_DIR, filename))
    plt.close()


def analyze_and_plot(df):
    # Gráfica de dispersión: fitness vs tiempo de inferencia (solo CPU)
    df_cpu_fitness = df[(df['device']=='cpu') & df['fitness'].notna() & df['inference_time'].notna()]
    # Usar solo un punto por modelo: el de mayor fitness si hay varios
    idx_cpu = df_cpu_fitness.groupby('model')['fitness'].idxmax()
    df_cpu_fitness = df_cpu_fitness.loc[idx_cpu].sort_values('params')
    if not df_cpu_fitness.empty:
        plt.figure(figsize=(10,6))
        ax = sns.scatterplot(data=df_cpu_fitness, x='inference_time', y='fitness', hue='model', s=120)
        # Ticks personalizados
        x = df_cpu_fitness['inference_time'].values.astype(float)
        y = df_cpu_fitness['fitness'].values.astype(float)
        ax.set_xticks(sorted(set(x)))
        ax.set_xticklabels([f'{int(p):,}' for p in sorted(set(x))], rotation=30)
        ax.set_yticks(sorted(set(y)))
        ax.grid(True, axis='both', linestyle='--', alpha=0.6)
        # Calcular y mostrar ms por punto de fitness
        for i, (xi, yi, model) in enumerate(zip(x, y, df_cpu_fitness['model'])):
            ms_per_fitness = xi / yi if yi > 0 else float('inf')
            ax.annotate(f'{ms_per_fitness:.1f}', (xi, yi), textcoords="offset points", xytext=(5,5), ha='left', fontsize=9, color='black', alpha=0.7)
        plt.title('Tiempo de inferencia (CPU) vs Fitness')
        plt.xlabel('Tiempo de inferencia (ms)')
        plt.ylabel('Fitness')
        plt.figtext(0.5, 0.01, 'Valor sobre cada punto: milisegundos proyectados para obtener 100% de fitness (ms/fitness)', ha='center', fontsize=10, color='gray')
        plt.tight_layout(rect=[0,0.03,1,1])
        plt.savefig(os.path.join(ANALYSIS_DIR, 'inference_cpu_vs_fitness.png'))
        plt.close()
    # Gráfica de dispersión: número de parámetros vs fitness
    # Usar solo un punto por modelo: el de mayor fitness si hay varios
    df_fitness = df[['model', 'params', 'fitness']].dropna()
    idx = df_fitness.groupby('model')['fitness'].idxmax()
    df_fitness = df_fitness.loc[idx].sort_values('params')
    plt.figure(figsize=(10,6))
    ax = sns.scatterplot(data=df_fitness, x='params', y='fitness', hue='model', s=120)
    # Ticks personalizados
    x = df_fitness['params'].values.astype(float)
    y = df_fitness['fitness'].values.astype(float)
    ax.set_xticks(sorted(set(x)))
    ax.set_xticklabels([f'{int(p):,}' for p in sorted(set(x))], rotation=30)
    ax.set_yticks(sorted(set(y)))
    ax.grid(True, axis='both', linestyle='--', alpha=0.6)
    # Calcular y mostrar millones de parámetros por punto de fitness
    for i, (xi, yi, model) in enumerate(zip(x, y, df_fitness['model'])):
        mp_per_fitness = (xi/1e6) / yi if yi > 0 else float('inf')
        ax.annotate(f'{mp_per_fitness:.2f}', (xi, yi), textcoords="offset points", xytext=(5,5), ha='left', fontsize=9, color='black', alpha=0.7)
    plt.title('Número de parámetros vs Fitness por modelo')
    plt.xlabel('Número de parámetros')
    plt.ylabel('Fitness')
    plt.figtext(0.5, 0.01, 'Valor sobre cada punto: millones de parámetros proyectados para obtener 100% de fitness (Mparams/fitness)', ha='center', fontsize=10, color='gray')
    plt.tight_layout(rect=[0,0.03,1,1])
    plt.savefig(os.path.join(ANALYSIS_DIR, 'params_vs_fitness.png'))
    plt.close()
    # Gráfica grupal de tiempo de inferencia por device y modelo
    # Ordenar modelos por número de parámetros (de menor a mayor)
    model_param_pairs = df[['model', 'params']].drop_duplicates().sort_values('params')
    model_order = model_param_pairs['model'].tolist()
    df_inf = df[['device', 'model', 'inference_time']].dropna()
    plt.figure(figsize=(10,6))
    ax = sns.barplot(data=df_inf, x='device', y='inference_time', hue='model', hue_order=model_order)
    # Sin escala logarítmica, eje y normal
    ax.set_yticks([])
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: ''))
    # Añadir valores sobre cada barra
    for container in ax.containers:
        ax.bar_label(container, fmt='%.2f', label_type='edge', padding=2, fontsize=9)
    ax.grid(True, axis='y', linestyle='--', alpha=0.6)
    plt.title('Tiempo de inferencia por dispositivo y modelo')
    plt.ylabel('Tiempo de inferencia (ms)')
    plt.xlabel('Dispositivo')
    plt.tight_layout()
    plt.savefig(os.path.join(ANALYSIS_DIR, 'inference_time_by_device_and_model.png'))
    plt.close()
    # Filtrar solo CPU para análisis principal
    df_cpu = df[df['device']=='cpu']
    df_gpu = df[df['device']=='gpu']
    # 1. Gráficas grupales por clase y generales para masks y boxes
    mask_metrics = ["Mask-P", "Mask-R", 'Mask-F1']
    box_metrics = ['Box-P', 'Box-R', 'Box-F1', 'mAP50', 'mAP50-95']
    classes = ['player', 'goal', 'ball', 'court']
    for cls in classes:
        plot_grouped_metrics_per_class(df_gpu, cls, mask_metrics, box_metrics, filename_prefix='class')

    gen_mask_metrics = ['precision_M', 'recall_M', 'mAP50_M', 'mAP50-95_M']
    gen_box_metrics = ['precision_B', 'recall_B', 'mAP50_B', 'mAP50-95_B']
    plot_grouped_metrics_general(df_gpu, gen_mask_metrics, gen_box_metrics, classes, filename_prefix='general')

def analyze_models(df):
    # Análisis textual minucioso por modelo
    df_cpu = df[df['device']=='cpu']
    lines = []
    for _, row in df_cpu.sort_values('model').iterrows():
        lines.append(f"Modelo: {row['model']}")
        lines.append(f"  Parámetros: {row['params']}")
        lines.append(f"  Tamaño imagen: {row['img_size']}")
        lines.append(f"  Tiempo inferencia (ms): {row['inference_time']}")
        lines.append(f"  Box-F1 (player): {row['Box-F1_player']}")
        lines.append(f"  mAP50 (player): {row['mAP50_player']}")
        lines.append(f"  Mask-F1 (player): {row['Mask-F1_player']}")
        lines.append(f"  mAP50-95 (player): {row['mAP50-95_player']}")
        lines.append(f"  Fitness global: {row['fitness']}")
        lines.append('')

    with open(os.path.join(ANALYSIS_DIR, 'analisis_modelos.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))

def main():
    df = collect_all_metrics()
    df.to_csv(os.path.join(ANALYSIS_DIR, 'metrics_summary.csv'), index=False)
    analyze_and_plot(df)
    analyze_models(df)
    print('Análisis y gráficas guardados en ./analysis')

if __name__ == '__main__':
    main()