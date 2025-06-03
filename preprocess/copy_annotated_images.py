import os
import shutil
from pathlib import Path

# --- CONFIGURACIÓN ---
# 1. Directorio que contiene TODAS tus imágenes originales (.jpg) (las 55k)
directorio_imagenes_originales = Path("frames_aleatorios")

# 2. Directorio que contiene SOLO los archivos de anotación .txt (los 4k generados)
directorio_anotaciones_txt = Path("output/segmentacion") # Ajusta si tus .txt no están en una subcarpeta 'labels'

# 3. Directorio donde quieres copiar las imágenes .jpg que SÍ tienen anotación
directorio_destino_imagenes = Path("frames_cvat")
# --- FIN DE CONFIGURACIÓN ---

def copiar_imagenes_anotadas(img_origen_dir, txt_anot_dir, img_destino_dir):
    """
    Copia los archivos de imagen (.jpg) desde img_origen_dir a img_destino_dir
    solo si existe un archivo .txt con el mismo nombre base en txt_anot_dir.
    """
    # Asegurarse de que los directorios de origen existen
    if not img_origen_dir.is_dir():
        print(f"Error: El directorio de imágenes originales '{img_origen_dir}' no existe.")
        return
    if not txt_anot_dir.is_dir():
        print(f"Error: El directorio de anotaciones '{txt_anot_dir}' no existe.")
        return

    # Crear el directorio de destino si no existe
    img_destino_dir.mkdir(parents=True, exist_ok=True)
    print(f"Directorio de destino: '{img_destino_dir}'")

    contador_copiadas = 0
    contador_txt_encontrados = 0
    contador_jpg_no_encontrados = 0

    print(f"Buscando archivos .txt en: '{txt_anot_dir}'")

    # Iterar sobre todos los archivos en el directorio de anotaciones
    for nombre_archivo_txt in os.listdir(txt_anot_dir):
        ruta_completa_txt = txt_anot_dir / nombre_archivo_txt

        # Procesar solo si es un archivo .txt
        if ruta_completa_txt.is_file() and nombre_archivo_txt.lower().endswith(".txt"):
            contador_txt_encontrados += 1
            # Obtener el nombre base del archivo (sin la extensión .txt)
            nombre_base = nombre_archivo_txt[:-4] # Elimina los últimos 4 caracteres (".txt")

            # Construir el nombre del archivo de imagen .jpg esperado
            nombre_archivo_jpg = nombre_base + ".jpg"
            ruta_imagen_original = img_origen_dir / nombre_archivo_jpg
            ruta_imagen_destino = img_destino_dir / nombre_archivo_jpg

            # Comprobar si el archivo .jpg correspondiente existe en el directorio de originales
            if ruta_imagen_original.is_file():
                try:
                    # Copiar el archivo .jpg al directorio de destino
                    shutil.copy2(ruta_imagen_original, ruta_imagen_destino)
                    # print(f"Copiado: '{nombre_archivo_jpg}' a '{img_destino_dir}'") # Descomentar para más detalle
                    contador_copiadas += 1
                except Exception as e:
                    print(f"Error al copiar '{nombre_archivo_jpg}': {e}")
            else:
                print(f"Advertencia: Anotación '{nombre_archivo_txt}' existe, pero la imagen '{nombre_archivo_jpg}' no se encontró en '{img_origen_dir}'.")
                contador_jpg_no_encontrados += 1
        elif ruta_completa_txt.is_file() and not nombre_archivo_txt.lower().endswith(".txt"):
            print(f"Ignorando archivo no .txt en el directorio de anotaciones: {nombre_archivo_txt}")


    print("\n--- Resumen del Proceso ---")
    print(f"Total de archivos .txt encontrados en '{txt_anot_dir}': {contador_txt_encontrados}")
    print(f"Imágenes .jpg copiadas exitosamente a '{img_destino_dir}': {contador_copiadas}")
    print(f"Imágenes .jpg correspondientes a .txt pero no encontradas en origen: {contador_jpg_no_encontrados}")

if __name__ == "__main__":
    # Validar que las rutas no estén vacías (puedes añadir validaciones más robustas)
    if str(directorio_imagenes_originales) == "ruta/a/tus/55k_imagenes_jpg" or \
       str(directorio_anotaciones_txt) == "ruta/a/tus/4k_anotaciones_txt/labels" or \
       str(directorio_destino_imagenes) == "ruta/a/imagenes_anotadas_seleccionadas":
        print("Error: Por favor, actualiza las rutas de los directorios en el script antes de ejecutar.")
    else:
        copiar_imagenes_anotadas(directorio_imagenes_originales, directorio_anotaciones_txt, directorio_destino_imagenes)