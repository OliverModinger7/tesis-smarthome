FROM python:3.9-slim

WORKDIR /app

# --- NUEVO: Evita la advertencia de root ---
ENV PIP_ROOT_USER_ACTION=ignore
ENV PYTHONUNBUFFERED=1

# Opcional: Actualiza pip antes de instalar nada (para quitar el aviso de nueva versión)
RUN pip install --upgrade pip

# Copiamos los requerimientos e instalamos
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copiamos el resto del código
COPY . .

CMD ["tail", "-f", "/dev/null"]
