

import numpy as np
from collections import deque
class FrameBuffer:
	"""
	Buffer temporal para almacenar los últimos N frames con detecciones y contexto.
	"""
	def __init__(self, maxlen=20):
		self.frames = deque(maxlen=maxlen)

	def add_frame(self, detections, image=None, timestamp=None):
		self.frames.append({
			'detections': detections,
			'image': image,
			'timestamp': timestamp
		})

	def get_last_n(self, n):
		return list(self.frames)[-n:]



	def detect_posesion_temporal(self, frame_buffer):
		"""
		Detecta el jugador con más posesión en los últimos N frames (más veces el más cercano al balón).
		Devuelve el id del jugador (o bbox) con más posesión.
		"""
		frames = frame_buffer.get_last_n(frame_buffer.frames.maxlen)
		if not frames:
			return None
		posesion_count = {}
		for f in frames:
			players = [r for r in f['detections'] if r['class'] == 'player']
			ball = [r for r in f['detections'] if r['class'] == 'sportsball']
			if not players or not ball:
				continue
			bx, by, bw, bh = ball[0]['bbox']
			ball_cx, ball_cy = bx + bw/2, by + bh/2
			min_dist = float('inf')
			closest_player = None
			for p in players:
				px, py, pw, ph = p['bbox']
				pcx, pcy = px + pw/2, py + ph/2
				dist = ((pcx-ball_cx)**2 + (pcy-ball_cy)**2)**0.5
				if dist < min_dist:
					min_dist = dist
					closest_player = tuple(p['bbox'])
			if closest_player:
				posesion_count[closest_player] = posesion_count.get(closest_player, 0) + 1
		if not posesion_count:
			return None
		return max(posesion_count, key=posesion_count.get)


	def detect_falta_temporal(self, frame_buffer, threshold_frames=3):
		"""
		Detecta falta si hay contacto (jugadores muy cerca) en varios frames consecutivos.
		threshold_frames: número de frames consecutivos con contacto para considerar falta.
		"""
		frames = frame_buffer.get_last_n(threshold_frames)
		if len(frames) < threshold_frames:
			return False
		contacto = 0
		for f in frames:
			players = [r for r in f['detections'] if r['class'] == 'player']
			for i, p1 in enumerate(players):
				px1, py1, pw1, ph1 = p1['bbox']
				pcx1, pcy1 = px1 + pw1/2, py1 + ph1/2
				for j, p2 in enumerate(players):
					if i >= j:
						continue
					px2, py2, pw2, ph2 = p2['bbox']
					pcx2, pcy2 = px2 + pw2/2, py2 + ph2/2
					dist = ((pcx1 - pcx2)**2 + (pcy1 - pcy2)**2)**0.5
					if dist < 15:
						contacto += 1
						break
				if contacto:
					break
		return contacto == threshold_frames


	def detect_disparo_temporal(self, frame_buffer, speed_threshold=20):
		"""
		Detecta disparo si el balón acelera hacia la portería en los últimos 2 frames.
		speed_threshold: velocidad mínima para considerar disparo.
		"""
		frames = frame_buffer.get_last_n(2)
		if len(frames) < 2:
			return False
		prev, curr = frames[0], frames[1]
		prev_ball = [r for r in prev['detections'] if r['class'] == 'sportsball']
		curr_ball = [r for r in curr['detections'] if r['class'] == 'sportsball']
		goal = [r for r in curr['detections'] if r['class'] == 'goal']
		if not prev_ball or not curr_ball or not goal:
			return False
		pbx, pby, pbw, pbh = prev_ball[0]['bbox']
		cbx, cby, cbw, cbh = curr_ball[0]['bbox']
		prev_cx, prev_cy = pbx + pbw/2, pby + pbh/2
		curr_cx, curr_cy = cbx + cbw/2, cby + cbh/2
		speed = ((curr_cx - prev_cx)**2 + (curr_cy - prev_cy)**2)**0.5
		gx, gy, gw, gh = goal[0]['bbox']
		goal_cx, goal_cy = gx + gw/2, gy + gh/2
		dir_to_goal = ((goal_cx - prev_cx) * (curr_cx - prev_cx) + (goal_cy - prev_cy) * (curr_cy - prev_cy)) > 0
		if speed > speed_threshold and dir_to_goal:
			return True
		return False
	"""
	Procesador lógico para detectar situaciones de fútbol sala a partir de detecciones YOLO.
	results: lista de detecciones YOLO (cada una debe tener clase, bbox, score, etc.)
	class_names: ['sportsball', 'goal', 'player', 'futsalcourt']
	"""
	def __init__(self, class_names):
		self.class_names = class_names  # ['sportsball', 'goal', 'player', 'futsalcourt']

	def clasificar_player_por_color(self, image, bbox, color_refs):
		"""
		Dada la imagen y el bbox, clasifica el tipo de player según el color predominante.
		color_refs: dict con {'portero': [BGR], 'arbitro': [BGR], 'jugador': [BGR]}
		Devuelve: 'portero', 'arbitro' o 'jugador'
		"""
		x, y, w, h = map(int, bbox)
		crop = image[y:y+h, x:x+w]
		if crop.size == 0:
			return 'jugador'  # fallback
		avg_color = np.mean(crop.reshape(-1, 3), axis=0)
		min_dist = float('inf')
		tipo = 'jugador'
		for k, ref in color_refs.items():
			dist = np.linalg.norm(avg_color - np.array(ref))
			if dist < min_dist:
				min_dist = dist
				tipo = k
		return tipo


	def detect_gol_temporal(self, frame_buffer, color_refs=None):
		"""
		Detecta gol usando varios frames: busca cruce del balón a la portería entre frames.
		frame_buffer: instancia de FrameBuffer
		color_refs: referencias de color para distinguir portero (opcional)
		Devuelve True si detecta gol en la secuencia, False si no.
		"""
		frames = frame_buffer.get_last_n(2)
		if len(frames) < 2:
			return False
		# Frame anterior y actual
		prev, curr = frames[0], frames[1]
		# Extraer detecciones relevantes
		prev_ball = [r for r in prev['detections'] if r['class'] == 'sportsball']
		curr_ball = [r for r in curr['detections'] if r['class'] == 'sportsball']
		goal = [r for r in curr['detections'] if r['class'] == 'goal']
		players = [r for r in curr['detections'] if r['class'] == 'player']
		if not prev_ball or not curr_ball or not goal:
			return False
		# Centro del balón en ambos frames
		pbx, pby, pbw, pbh = prev_ball[0]['bbox']
		cbx, cby, cbw, cbh = curr_ball[0]['bbox']
		prev_cx, prev_cy = pbx + pbw/2, pby + pbh/2
		curr_cx, curr_cy = cbx + cbw/2, cby + cbh/2
		gx, gy, gw, gh = goal[0]['bbox']
		# Si el balón estaba fuera y ahora está dentro de la portería
		prev_in_goal = gx < prev_cx < gx+gw and gy < prev_cy < gy+gh
		curr_in_goal = gx < curr_cx < gx+gw and gy < curr_cy < gy+gh
		if not prev_in_goal and curr_in_goal:
			# Comprobar portero si hay imagen y color_refs
			if players and curr.get('image') is not None and color_refs is not None:
				for p in players:
					tipo = self.clasificar_player_por_color(curr['image'], p['bbox'], color_refs)
					if tipo == 'portero':
						px, py, pw, ph = p['bbox']
						pcx, pcy = px + pw/2, py + ph/2
						if gx < pcx < curr_cx:
							return False
			return True
		return False

