# AgroVision AI — Monitoramento com YOLO + Agente Ollama

Sistema de monitoramento visual com detecção de objetos (YOLOv8), persistência em SQLite, e **agente de IA local** que analisa eventos em linguagem natural via Ollama.

Desenvolvido como material didático para Engenharia de Software e ADS.

---

## 🧠 O que o sistema faz

1. **Lê** uma câmera local, arquivo `.mp4` ou stream público autorizado
2. **Detecta** objetos com YOLOv8 (`person`, `car`, `truck`, `bus`, `motorcycle`)
3. **Salva** eventos com label, confiança, horário e imagem em SQLite
4. **Exibe** o monitoramento em um dashboard web em tempo real
5. **Responde** perguntas sobre os eventos via chat com o **Agente AgroVision**
6. **Explica** risco operacional e sugere próxima ação em português

---

## 🏗️ Arquitetura

```
app.py                        → Rotas FastAPI e startup
services/
  config.py                   → Configurações e variáveis de ambiente
  schemas.py                  → Modelos Pydantic (ChatRequest)
  event_repository.py         → SQLite: salva e lista eventos
  video_monitor.py            → Câmera + OpenCV + YOLO + stream MJPEG
  ollama_client.py            → Comunicação HTTP streaming com Ollama
  monitoring_agent.py         → Perfil do agente, contexto e mensagens
templates/
  index.html                  → Dashboard com feed, eventos e chat
```

### Diferença entre YOLO, Ollama e Agente

| Componente | Função |
|---|---|
| **YOLO** | Predição visual — detecta objetos nos frames |
| **Ollama** | Servidor LLM local — gera respostas em texto |
| **Agente** | Camada Python que organiza identidade, contexto e regras para o Ollama |

---

## 🚀 Como rodar

### 1. Pré-requisitos

- Python 3.10+ ou 3.11
- [Ollama](https://ollama.com/download) instalado
- Modelo baixado:

```bash
ollama pull llama3
```

### 2. Ambiente virtual

```bash
cd agrovision_ia
python -m venv .venv

# Windows
.\.venv\Scripts\Activate.ps1

# Linux/macOS
source .venv/bin/activate
```

### 3. Instalar dependências

```bash
pip install -r requirements.txt
```

### 4. Configurar `.env`

```bash
cp .env.example .env
# Edite conforme necessário
```

### 5. Subir o Ollama (se não estiver rodando)

```bash
ollama serve
```

### 6. Iniciar o backend

```bash
python -m uvicorn app:app --reload
```

### 7. Abrir o painel

```
http://127.0.0.1:8000
```

---

## 🔍 Rotas disponíveis

| Rota | Descrição |
|---|---|
| `GET /` | Dashboard principal |
| `GET /health` | Status do serviço |
| `GET /camera/status` | Status da câmera |
| `GET /frame` | Frame atual como JPEG |
| `GET /video_feed` | Stream MJPEG contínuo |
| `GET /events` | Lista de eventos detectados |
| `GET /agent/status` | Perfil e contexto atual do agente |
| `GET /ollama/status` | Status do Ollama e modelo |
| `POST /chat` | Chat com o Agente AgroVision (streaming) |

---

## 💬 Perguntas para testar o agente

- `Leia os eventos recentes e avalie o risco.`
- `Qual deve ser a próxima ação?`
- `Resuma a situação em 3 pontos.`
- `Isso parece normal ou exige atenção?`
- `Existe algum padrão no monitoramento atual?`

---

## 🌐 Trocar a câmera

Edite no `.env`:

```env
# Webcam local
CAMERA_SOURCE=0

# Arquivo de vídeo
CAMERA_SOURCE=teste.mp4

# Stream público autorizado (Caltrans)
CAMERA_SOURCE=https://wzmedia.dot.ca.gov/D11/C214_SB_5_at_Via_De_San_Ysidro.stream/playlist.m3u8
```

---

## ⚖️ Cuidados éticos e legais

- Use apenas câmeras **públicas oficiais** ou **privadas com autorização**
- O agente **não identifica pessoas** — fala apenas sobre eventos e riscos
- Não armazene dados sensíveis desnecessários
- Finalidade: **didática ou operacional legítima**

---

## 📦 Versões

```
Python:     3.11
Ollama:     0.20.7+
FastAPI:    0.115.0
YOLO:       ultralytics 8.3.0 (yolov8n.pt)
LLM:        llama3 (padrão)
```

---

**Jefferson Vorpagel · Abril 2026 · Material didático — Engenharia de Software / ADS**
