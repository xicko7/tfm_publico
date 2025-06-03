import video_analysis as va
import sys
import streamlit as st
import moviepy as mp
from PIL import Image
from streamlit_cropper import st_cropper
import os
import tempfile
import logging
import time

# --- Configuración del Logging ---
log_format = '%(asctime)s - %(levelname)s - %(funcName)s - %(lineno)d - %(message)s'
logging.basicConfig(stream=sys.stderr, level=logging.INFO, format=log_format, datefmt='%Y-%m-%d %H:%M:%S')
logger = logging.getLogger(__name__)

# --- Estado de Sesión (Optimizado) ---
def init_session_state_for_new_video(duration_val=None):
    # st.session_state.preview_time_val = 0.0 # REMOVED: Preview time slider is removed
    st.session_state.trim_start_val = 0.0
    st.session_state.trim_end_val = duration_val if duration_val is not None else 0.0
    st.session_state.crop_box_coords = None
    st.session_state.processed_video_path = None
    logger.info("Estado de sesión de edición reiniciado para nuevo vídeo.")

if 'video_loaded_path_key' not in st.session_state:
    st.session_state.video_loaded_path_key = None
    init_session_state_for_new_video()


# --- Funciones Auxiliares (Cacheadas) ---
@st.cache_data
def get_video_properties(video_path_for_cache, _video_bytes_key):
    logger.info(f"Obteniendo propiedades del vídeo: {video_path_for_cache}")
    try:
        with mp.VideoFileClip(video_path_for_cache) as clip:
            props = (clip.duration, clip.size[0], clip.size[1], clip.fps)
        logger.info(f"Propiedades obtenidas: Duración={props[0]:.2f}s, Tamaño={props[1]}x{props[2]}, FPS={props[3]:.2f}")
        return props
    except Exception as e:
        logger.error(f"Error al obtener propiedades del vídeo '{video_path_for_cache}': {e}", exc_info=True)
        st.error(f"Error al cargar propiedades: {e}")
        return None, None, None, None

@st.cache_data
def get_frame_pil_at_time(video_path_for_cache, time_sec, _video_bytes_key):
    logger.info(f"Extrayendo frame en {time_sec:.2f}s desde {video_path_for_cache}")
    clamped_time_sec_for_log = float(time_sec) # For logging in case of error, ensure it's float
    try:
        with mp.VideoFileClip(video_path_for_cache) as clip:
            clamped_time_sec = max(0.0, min(float(time_sec), clip.duration - 0.01 if clip.duration > 0 else 0.0))
            clamped_time_sec_for_log = clamped_time_sec # Update for logging if clamping happens
            frame_np = clip.get_frame(clamped_time_sec)
        pil_image = Image.fromarray(frame_np)
        logger.info(f"Frame extraído en {clamped_time_sec:.2f}s. Dimensiones PIL: {pil_image.size}")
        return pil_image
    except Exception as e:
        logger.warning(f"Advertencia extrayendo frame en {time_sec:.2f}s (intentado {clamped_time_sec_for_log:.2f}s): {e}", exc_info=False)
        return None


st.set_page_config(layout="centered", page_title="Editor de Vídeo Pro", initial_sidebar_state="expanded")
def main_video_editor_app():
    # --- Configuración de la Página ---
    st.title("✂️ Editor de Vídeo Pro")

    status_placeholder = st.empty()

    st.sidebar.header("📁 1. Cargar Vídeo")
    uploaded_file = st.sidebar.file_uploader("Sube tu vídeo", type=["mp4", "mov", "avi", "mkv", "webm"])

    current_video_path = None
    current_video_bytes_key = None
    video_properties = None

    if uploaded_file:
        temp_dir = tempfile.gettempdir()
        video_file_key = f"{uploaded_file.name}_{uploaded_file.size}"

        if st.session_state.video_loaded_path_key != video_file_key:
            logger.info(f"Nuevo vídeo detectado o recargado: {uploaded_file.name}")
            
            # MODIFIED: Clean up previous processed video if original video changes
            if st.session_state.get('processed_video_path') and os.path.exists(st.session_state.processed_video_path):
                try:
                    old_processed_path = st.session_state.processed_video_path
                    os.unlink(old_processed_path)
                    logger.info(f"Previous processed file '{old_processed_path}' deleted due to new video upload.")
                    st.session_state.processed_video_path = None # Clear path from session
                except Exception as e_del_old_proc:
                    logger.warning(f"Could not delete previous processed file '{st.session_state.processed_video_path}': {e_del_old_proc}")

            status_placeholder.empty()

            # Clean up the previous temporary uploaded file
            if hasattr(st.session_state, 'current_video_temp_file_object') and \
            st.session_state.current_video_temp_file_object is not None:
                try:
                    # File object might be closed already, access name directly
                    temp_file_name_to_delete = st.session_state.current_video_temp_file_object.name
                    # Ensure it's not closed before trying to close
                    if not st.session_state.current_video_temp_file_object.closed:
                        st.session_state.current_video_temp_file_object.close()
                    if os.path.exists(temp_file_name_to_delete):
                        os.unlink(temp_file_name_to_delete)
                    logger.info(f"Archivo temporal anterior '{temp_file_name_to_delete}' cerrado y eliminado.")
                except Exception as e_clean:
                    logger.warning(f"Error al limpiar archivo temporal anterior: {e_clean}")

            # Create new temporary file for the uploaded video
            file_ext = os.path.splitext(uploaded_file.name)[1]
            temp_file_obj = tempfile.NamedTemporaryFile(delete=False, suffix=file_ext, dir=temp_dir)
            temp_file_obj.write(uploaded_file.getvalue())
            current_video_path = temp_file_obj.name
            temp_file_obj.close() # Close file handle, file persists due to delete=False
            
            st.session_state.current_video_temp_file_object = temp_file_obj # Store the file object (mainly for its .name)
            logger.info(f"Vídeo '{uploaded_file.name}' guardado temporalmente en: {current_video_path}")
            
            current_video_bytes_key = uploaded_file.getvalue() # For cache invalidation
            video_properties = get_video_properties(current_video_path, current_video_bytes_key)
            
            st.session_state.video_loaded_path_key = video_file_key
            st.session_state.current_video_path_in_state = current_video_path
            
            if video_properties and video_properties[0] is not None:
                init_session_state_for_new_video(duration_val=video_properties[0])
            else: # Error loading properties
                init_session_state_for_new_video()
                st.sidebar.error("No se pudieron leer las propiedades del vídeo.")
                current_video_path = None # Prevent further processing
                
        else: # Video file has not changed, use path and props from session state
            current_video_path = st.session_state.current_video_path_in_state
            current_video_bytes_key = uploaded_file.getvalue() # Assume if key is same, bytes are too (for cache)
            video_properties = get_video_properties(current_video_path, current_video_bytes_key)
            if not (video_properties and video_properties[0] is not None):
                current_video_path = None # Invalidate if properties fail on reload

    else: # No file uploaded
        if st.session_state.video_loaded_path_key is not None: # If there was a video before
            # Clean up the last uploaded temporary file
            if hasattr(st.session_state, 'current_video_temp_file_object') and \
            st.session_state.current_video_temp_file_object is not None:
                try:
                    temp_file_path_to_delete = st.session_state.current_video_temp_file_object.name
                    if not st.session_state.current_video_temp_file_object.closed:
                        st.session_state.current_video_temp_file_object.close()
                    if os.path.exists(temp_file_path_to_delete):
                        os.unlink(temp_file_path_to_delete)
                        logger.info(f"Archivo temporal '{temp_file_path_to_delete}' eliminado al quitar el vídeo.")
                except Exception as e_clean_final:
                    logger.warning(f"Error al eliminar el archivo temporal final: {e_clean_final}")
                del st.session_state.current_video_temp_file_object # Remove from session

            # MODIFIED: Also clean up processed video if original video is removed
            if st.session_state.get('processed_video_path') and os.path.exists(st.session_state.processed_video_path):
                try:
                    old_processed_path = st.session_state.processed_video_path
                    os.unlink(old_processed_path)
                    logger.info(f"Processed file '{old_processed_path}' deleted as original video was removed.")
                except Exception as e_del_old_proc_on_remove:
                    logger.warning(f"Could not delete processed file '{st.session_state.processed_video_path}' on original removal: {e_del_old_proc_on_remove}")

            st.session_state.video_loaded_path_key = None
            init_session_state_for_new_video() # Resets all relevant states including processed_video_path
            status_placeholder.info("👋 Sube un vídeo desde la barra lateral para comenzar.", icon="⬆️")


    # --- Sección de Edición (only if video is valid) ---
    if current_video_path and video_properties and video_properties[0] is not None:
        duration, vid_width, vid_height, fps = video_properties

        st.sidebar.markdown("---")
        st.sidebar.header("⚙️ 2. Definir Edición")

        # --- Trim Controls ---
        st.sidebar.subheader("🕒 Trim") # MODIFIED: Subheader updated
        trim_start, trim_end = st.sidebar.slider(
            "Selecciona INICIO y FIN del trim (segundos):",
            min_value=0.0, max_value=duration,
            value=(st.session_state.trim_start_val, st.session_state.trim_end_val),
            step=0.01, key="trim_slider"
        )
        st.session_state.trim_start_val, st.session_state.trim_end_val = trim_start, trim_end

        # MODIFIED: Caption updated to reflect preview frame source
        st.sidebar.caption(f"Trim de {trim_start:.2f}s a {trim_end:.2f}s. "
                        f"El frame para el crop se toma del tiempo de INICIO del trim.")

        # --- Preview and Crop (main body) ---
        st.subheader("🖼️ Previsualización y Área de Crop")
        # MODIFIED: Use trim_start for preview frame
        preview_frame_pil = get_frame_pil_at_time(current_video_path, trim_start, current_video_bytes_key)

        if preview_frame_pil:
            aspect_ratio_cropper = None 
            box_color_cropper = 'rgba(0, 0, 0, 0.6)' # Dark overlay for better contrast with white crop box

            # MODIFIED: Ensure initial crop box covers full image if not set or reset
            if not st.session_state.get('crop_box_coords') and preview_frame_pil:
                st.session_state.crop_box_coords = {
                    'left': 0, 
                    'top': 0, 
                    'width': preview_frame_pil.size[0], 
                    'height': preview_frame_pil.size[1]
                }
            
            initial_crop_dict = st.session_state.crop_box_coords # Use current or newly defaulted coords

            cropped_coords_dict = st_cropper(
                preview_frame_pil,
                realtime_update=True,
                box_color=box_color_cropper,
                aspect_ratio=aspect_ratio_cropper,
                return_type='box',
                key="main_cropper" # Key ensures state persistence for the cropper component
            )

            if cropped_coords_dict:
                # Validate coordinates from cropper against preview frame dimensions
                img_w, img_h = preview_frame_pil.size
                valid_left = max(0, int(cropped_coords_dict['left']))
                valid_top = max(0, int(cropped_coords_dict['top']))
                valid_width = max(0, min(int(cropped_coords_dict['width']), img_w - valid_left))
                valid_height = max(0, min(int(cropped_coords_dict['height']), img_h - valid_top))

                new_valid_coords = {'left': valid_left, 'top': valid_top, 'width': valid_width, 'height': valid_height}
                # Only trigger a rerun by updating session state if coords actually change
                if new_valid_coords != st.session_state.crop_box_coords :
                    st.session_state.crop_box_coords = new_valid_coords
                    # st.rerun() # Implicitly handled by Streamlit on session state change

            # Display current crop info
            if st.session_state.crop_box_coords:
                cc = st.session_state.crop_box_coords
                st.caption(f"Área de crop definida: X1={cc['left']}, Y1={cc['top']}, "
                        f"Ancho={cc['width']}, Alto={cc['height']}")
            else:
                # Should not happen if default crop is set correctly
                st.caption("Define el área de crop arrastrando el rectángulo sobre la imagen.")
        else:
            st.warning("No se pudo cargar el frame de preview. Verifica el vídeo o el tiempo de INICIO del trim seleccionado.")


        # --- Process and Save Button ---
        st.sidebar.markdown("---")
        st.sidebar.header("🚀 3. Generar Vídeo")
        if st.sidebar.button("Aplicar Cambios y Generar", type="primary", key="generate_button"):
            status_placeholder.info("⏳ Preparando para procesar...")
            time.sleep(0.5) # Small pause for message visibility
            
            final_trim_start = st.session_state.trim_start_val
            final_trim_end = st.session_state.trim_end_val
            final_crop_for_moviepy = None # Will be (x1, y1, x2, y2)

            if st.session_state.crop_box_coords:
                cb = st.session_state.crop_box_coords
                # Convert {left, top, width, height} to MoviePy's (x1, y1, x2, y2)
                crop_x1 = cb['left']
                crop_y1 = cb['top']
                crop_x2 = cb['left'] + cb['width']
                crop_y2 = cb['top'] + cb['height']

                # Ensure width and height are positive
                if crop_x2 > crop_x1 and crop_y2 > crop_y1:
                    final_crop_for_moviepy = (crop_x1, crop_y1, crop_x2, crop_y2)
                    logger.info(f"Parámetros de CROP para MoviePy: x1={crop_x1}, y1={crop_y1}, x2={crop_x2}, y2={crop_y2}")
                else:
                    logger.warning("Área de crop inválida (ancho/alto <=0). No se aplicará crop.")
                    st.warning("El área de crop no es válida y no se aplicará.")
            
            # Display processing message
            with status_placeholder.container():
                st.markdown("<br>", unsafe_allow_html=True) # Spacer
                st.markdown("<h2 style='text-align: center;'>⚙️ Procesando tu vídeo...</h2>", unsafe_allow_html=True)
                st.markdown("<p style='text-align: center;'>Esto puede tardar unos momentos. Por favor, espera.</p>", unsafe_allow_html=True)
                
                with st.spinner("Transformando..."): # Streamlit spinner
                    clip_to_process = None # Define for finally block
                    try:
                        logger.info(f"Iniciando procesamiento. Video: {current_video_path}")
                        logger.info(f"TRIM: {final_trim_start:.2f}s a {final_trim_end:.2f}s")
                        
                        # MODIFIED: Delete previous processed video file before creating a new one
                        if st.session_state.get('processed_video_path') and os.path.exists(st.session_state.processed_video_path):
                            try:
                                old_processed_path = st.session_state.processed_video_path
                                os.unlink(old_processed_path)
                                logger.info(f"Previous processed file '{old_processed_path}' deleted before new processing.")
                                st.session_state.processed_video_path = None # Clear path from session
                            except Exception as e_del_old_proc:
                                logger.warning(f"Could not delete previous processed file '{st.session_state.processed_video_path}': {e_del_old_proc}")

                        clip_to_process = mp.VideoFileClip(current_video_path)
                        
                        # 1. Apply Trim
                        time_tolerance = 0.05 # 50ms
                        # Apply trim if start/end times are significantly different from full clip, or if trim is invalid (start >= end)
                        if abs(final_trim_start - 0.0) > time_tolerance or \
                        abs(final_trim_end - clip_to_process.duration) > time_tolerance or \
                        final_trim_start > final_trim_end : # Also catches invalid trim where start >= end
                            
                            if final_trim_start >= final_trim_end: # Explicit check for invalid range
                                logger.error(f"Trim inválido: inicio ({final_trim_start}) >= fin ({final_trim_end}). Usando clip completo para duración.")
                                st.warning(f"Trim inválido (inicio >= fin). Se usará el clip completo para la duración.")
                                # No subclip, use original clip duration for subsequent operations if needed
                            else:
                                logger.info(f"Aplicando trim: {final_trim_start}s - {final_trim_end}s")
                                clip_to_process = clip_to_process[final_trim_start:final_trim_end] # Using subclip explicitly
                                logger.info(f"Trim aplicado. Nueva duración: {clip_to_process.duration:.2f}s")
                        else:
                            logger.info("Trim no es significativamente diferente del clip completo. Saltando subclip.")
                        
                        # 2. Apply Crop
                        if final_crop_for_moviepy:
                            cx1, cy1, cx2, cy2 = final_crop_for_moviepy
                            # Validate crop coordinates against the current (possibly trimmed) clip's dimensions
                            logger.info(f"Aplicando crop con moviepy: x1={cx1}, y1={cy1}, x2={cx2}, y2={cy2}. Clip size: {clip_to_process.w}x{clip_to_process.h}")
                            
                            if not (0 <= cx1 < clip_to_process.w and 0 <= cy1 < clip_to_process.h and \
                                    cx1 < cx2 <= clip_to_process.w and cy1 < cy2 <= clip_to_process.h):
                                st.error(f"Error: Coordenadas de crop ({cx1},{cy1},{cx2},{cy2}) fuera de los límites del clip actual ({clip_to_process.w}x{clip_to_process.h}) después del trim. No se aplicó crop.")
                                logger.error(f"Coordenadas de crop finales ({cx1},{cy1},{cx2},{cy2}) inválidas para el clip de tamaño {clip_to_process.w}x{clip_to_process.h}.")
                            else:
                                clip_to_process = clip_to_process.with_effects([mp.vfx.Crop(x1=cx1, y1=cy1, x2=cx2, y2=cy2)])
                                logger.info(f"Crop aplicado. Nuevas dimensiones del clip: {clip_to_process.size}")
                        else:
                            logger.info("No hay crop definido o es inválido. Saltando vfx.crop.")

                        # Prepare output filename and path
                        output_base, _ = os.path.splitext(os.path.basename(uploaded_file.name))
                        ts = int(time.time()) # Timestamp for uniqueness
                        output_filename = f"processed_{output_base}_{ts}.mp4" # Force .mp4
                        
                        processed_temp_dir = tempfile.gettempdir() # Use system temp dir
                        final_output_path = os.path.join(processed_temp_dir, output_filename)

                        logger.info(f"Escribiendo vídeo procesado a: {final_output_path}")
                        
                        # Write the video file
                        write_start_time = time.time()
                        clip_to_process.write_videofile(final_output_path, 
                                            codec="libx264", 
                                            audio_codec="aac",
                                            threads=os.cpu_count() or 2, # Use available CPUs or default to 2
                                            preset='medium', # Balance quality/speed
                                            logger=None) # Suppress MoviePy's verbose logger
                        write_duration = time.time() - write_start_time
                        
                        logger.info(f"Vídeo procesado y guardado en {final_output_path}. Tiempo de escritura: {write_duration:.2f}s")
                        # --- FIX: Cerrar explícitamente el clip tras escribir el vídeo ---
                        clip_to_process.close()
                        logger.info("Clip cerrado tras guardar el vídeo procesado.")
                        va.run_video_analysis(final_output_path)
                        
                        # Update UI with success message and path to processed video
                        status_placeholder.success(f"¡Vídeo procesado exitosamente en {write_duration:.2f} segundos!")
                        st.session_state.processed_video_path = final_output_path
                        
                    except Exception as e_process:
                        status_placeholder.error(f"Error durante el procesamiento: {e_process}")
                        logger.error(f"Error catastrófico procesando vídeo: {e_process}", exc_info=True)


        # --- Display Processed Video and Download Button ---
        # This section is outside the "generate" button logic, so it shows if a processed video exists in session
        if st.session_state.get('processed_video_path') and os.path.exists(st.session_state.processed_video_path):
            st.sidebar.markdown("---")
            st.sidebar.header("🎉 4. Resultado")
            try:
                st.sidebar.video(st.session_state.processed_video_path)
                with open(st.session_state.processed_video_path, "rb") as f_processed:
                    st.sidebar.download_button(
                        label="Descargar Vídeo Procesado",
                        data=f_processed,
                        file_name=os.path.basename(st.session_state.processed_video_path), # Dynamic filename
                        mime="video/mp4",
                        key="download_button_final"
                    )
            except Exception as e_display_processed:
                # This can happen if the file was deleted externally or path is stale
                st.sidebar.error(f"No se pudo mostrar/descargar el vídeo procesado. Puede que necesite ser regenerado.")
                logger.error(f"Error al mostrar/descargar vídeo procesado final '{st.session_state.processed_video_path}': {e_display_processed}", exc_info=True)
                # Optionally, clear the path if it's causing issues to prevent repeated errors
                # st.session_state.processed_video_path = None 

    elif not uploaded_file:
        # This will be the default message when no file is uploaded.
        # It's set when state is reset after removing a file, or initially if status_placeholder hasn't been used yet.
        status_placeholder.info("👋 Sube un vídeo desde la barra lateral para comenzar.", icon="⬆️")

if __name__ == "__main__" or True:
    main_video_editor_app()