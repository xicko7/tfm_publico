# app/view/utils.py
def format_time(seconds):
    days = int(seconds // 86400)
    hours = int((seconds % 86400) // 3600)
    minutes = int((seconds % 3600) // 60)
    seconds = int(seconds % 60)
    time_str = ""
    if days > 0:
        time_str += f"{days}d "
    if hours > 0 or days > 0:
        time_str += f"{hours}h "
    if minutes > 0 or hours > 0 or days > 0:
        time_str += f"{minutes}min "
    time_str += f"{seconds}segs"
    return time_str

def inference_callback(result, idx):
    import time
    time.sleep(0.5)
    # Aquí puedes añadir lógica de callback para la inferencia si es necesario
