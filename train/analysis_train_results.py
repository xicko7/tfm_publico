
import pandas as pd
import matplotlib.pyplot as plt
import os
import yaml

def analizar_modelo(model_dir, comparativo=False, modelos_data=None):
    results_path = os.path.join(model_dir, 'results.csv')
    args_path = os.path.join(model_dir, 'args.yaml')
    nombre_modelo = os.path.basename(model_dir)
    print(f'\n===== Análisis para modelo: {nombre_modelo} =====')
    if not os.path.exists(results_path):
        print(f'No se encontró results.csv en {model_dir}')
        return
    # Cargar datos
    df = pd.read_csv(results_path)
    # Definir métricas
    metrics = [
        ('train/box_loss', 'Pérdida de caja (train)'),
        ('train/seg_loss', 'Pérdida de segmentación (train)'),
        ('train/cls_loss', 'Pérdida de clase (train)'),
        ('train/dfl_loss', 'Pérdida DFL (train)'),
        ('val/box_loss', 'Pérdida de caja (val)'),
        ('val/seg_loss', 'Pérdida de segmentación (val)'),
        ('val/cls_loss', 'Pérdida de clase (val)'),
        ('val/dfl_loss', 'Pérdida DFL (val)'),
        ('metrics/precision(B)', 'Precisión (B)'),
        ('metrics/recall(B)', 'Recall (B)'),
        ('metrics/mAP50(B)', 'mAP50 (B)'),
        ('metrics/mAP50-95(B)', 'mAP50-95 (B)'),
        ('metrics/precision(M)', 'Precisión (M)'),
        ('metrics/recall(M)', 'Recall (M)'),
        ('metrics/mAP50(M)', 'mAP50 (M)'),
        ('metrics/mAP50-95(M)', 'mAP50-95 (M)'),
    ]
    # Carpeta de salida
    if not comparativo:
        output_dir = os.path.join('train/plots', nombre_modelo)
        os.makedirs(output_dir, exist_ok=True)
        # Graficar cada métrica individual
        for col, label in metrics:
            if col in df.columns:
                plt.figure()
                plt.plot(df['epoch'], df[col], marker=',')
                plt.title(f'{nombre_modelo}: {label}')
                plt.xlabel('Época')
                plt.ylabel(label)
                plt.grid(True)
                plt.tight_layout()
                plt.savefig(os.path.join(output_dir, f'{col.replace("/", "_")}.png'))
                plt.close()
        # Pérdidas conjuntas
        plt.figure()
        for col, label in [('train/box_loss','Box Loss (train)'),('val/box_loss','Box Loss (val)'),('train/seg_loss','Seg Loss (train)'),('val/seg_loss','Seg Loss (val)'),('train/cls_loss','Cls Loss (train)'),('val/cls_loss','Cls Loss (val)')]:
            if col in df.columns:
                plt.plot(df['epoch'], df[col], label=label)
        plt.title(f'{nombre_modelo}: Pérdidas de entrenamiento y validación')
        plt.xlabel('Época')
        plt.ylabel('Pérdida')
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'losses_train_val.png'))
        plt.close()
        # Precisión y recall
        plt.figure()
        for col, label in [('metrics/precision(B)','Precisión (B)'),('metrics/recall(B)','Recall (B)'),('metrics/precision(M)','Precisión (M)'),('metrics/recall(M)','Recall (M)')]:
            if col in df.columns:
                plt.plot(df['epoch'], df[col], label=label)
        plt.title(f'{nombre_modelo}: Precisión y Recall')
        plt.xlabel('Época')
        plt.ylabel('Valor')
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'precision_recall.png'))
        plt.close()
        # Tiempo por época
        if 'time' in df.columns:
            plt.figure()
            plt.plot(df['epoch'], df['time'], marker='.', color='purple')
            plt.title(f'{nombre_modelo}: Tiempo por época')
            plt.xlabel('Época')
            plt.ylabel('Tiempo (s)')
            plt.grid(True)
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, 'tiempo_por_epoca.png'))
            plt.close()
    else:
        # Gráficas comparativas entre modelos
        # Para cada métrica, graficar todos los modelos juntos
        output_dir = os.path.join('train/plots', 'seg') 
        for col, label in metrics:
            plt.figure()
            for nombre, d in modelos_data.items():
                if col in d.columns:
                    plt.plot(d['epoch'], d[col], marker=',', label=nombre)
            plt.title(f'Comparativa: {label}')
            plt.xlabel('Época')
            plt.ylabel(label)
            plt.legend()
            plt.grid(True)
            plt.tight_layout()
            plt.savefig(os.path.join(os.path.dirname(output_dir), f'comparativa_{col.replace("/", "_")}.png'))
            plt.close()
        # Comparativa de tiempo por época
        plt.figure()
        for nombre, d in modelos_data.items():
            if 'time' in d.columns:
                plt.plot(d['epoch'], d['time'], marker=',', label=nombre)
        plt.title('Comparativa: Tiempo por época')
        plt.xlabel('Época')
        plt.ylabel('Tiempo (s)')
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(os.path.dirname(output_dir), 'comparativa_tiempo_por_epoca.png'))
        plt.close()
    # Análisis de argumentos
    if os.path.exists(args_path):
        with open(args_path, 'r', encoding='utf-8') as f:
            args = yaml.safe_load(f)
        relevant_args = [
            'epochs', 'batch', 'imgsz', 'optimizer', 'lr0', 'lrf', 'momentum', 'weight_decay',
            'warmup_epochs', 'warmup_momentum', 'warmup_bias_lr', 'box', 'cls', 'dfl', 'dropout',
            'device', 'workers', 'seed', 'deterministic', 'single_cls', 'rect', 'cos_lr', 'amp',
            'multi_scale', 'overlap_mask', 'mask_ratio', 'val', 'split', 'iou', 'max_det', 'plots',
            'augment', 'hsv_h', 'hsv_s', 'hsv_v', 'degrees', 'translate', 'scale', 'shear', 'perspective',
            'flipud', 'fliplr', 'mosaic', 'mixup', 'cutmix', 'copy_paste', 'auto_augment', 'erasing'
        ]
        print('--- Argumentos relevantes del entrenamiento ---')
        for key in relevant_args:
            if key in args:
                print(f'{key}: {args[key]}')
    else:
        print('No se encontró args.yaml para este modelo.')
    print(f'Gráficas guardadas en: {output_dir}')

def buscar_modelos_con_results(train_dir):
    modelos = []
    for root, dirs, files in os.walk(train_dir):
        if 'results.csv' in files:
            modelos.append(root)
    return modelos

if __name__ == '__main__':
    train_dir = os.path.dirname("train/results/")
    modelos = buscar_modelos_con_results(train_dir)
    if not modelos:
        print('No se encontraron modelos con results.csv en el directorio train.')
    # Separar pose de los demás
    modelos_pose = [m for m in modelos if os.path.basename(m).lower() == 'pose']
    modelos_otros = [m for m in modelos if os.path.basename(m).lower() != 'pose']
    # Procesar pose individualmente
    for modelo_dir in modelos_pose:
        analizar_modelo(modelo_dir, comparativo=False)
    # Procesar comparativo para los demás
    if modelos_otros:
        modelos_data = {}
        for modelo_dir in modelos_otros:
            nombre = os.path.basename(modelo_dir)
            results_path = os.path.join(modelo_dir, 'results.csv')
            if os.path.exists(results_path):
                modelos_data[nombre] = pd.read_csv(results_path)
        # Usar el primer modelo como referencia para la ruta de guardado
        analizar_modelo(modelos_otros[0], comparativo=True, modelos_data=modelos_data)
