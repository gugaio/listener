# meeting-listener

Fase 4 revisada: captura em chunks, VAD simples por energia e transcrição real com `parakeet-mlx` no macOS.

## Objetivo atual

O projeto grava áudio do microfone, detecta segmentos de fala e transcreve cada segmento com `parakeet-mlx`, gerando WAV, metadados de segmentos e transcript em JSON.

## Escolha da biblioteca ASR

Foi escolhida `parakeet-mlx` porque ela encaixa melhor no macOS com Apple Silicon do que a stack do NeMo, mantendo uso local e integração simples via Python.

## Requisitos

- macOS
- Python 3.11+
- `portaudio` instalado no sistema

## Instalação

```bash
brew install portaudio
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Se você estiver usando `uv`:

```bash
uv sync --extra dev
```

## Uso

Listar dispositivos de entrada:

```bash
meeting-listener devices
```

Gravar por 30 segundos e transcrever com o modelo padrão:

```bash
meeting-listener record --duration 30
```

Usar outro modelo do `parakeet-mlx`:

```bash
meeting-listener record \
  --duration 30 \
  --asr-model mlx-community/parakeet-tdt-0.6b-v3
```

Gravar com logs detalhados:

```bash
meeting-listener record --duration 30 --log-level DEBUG
```

Parar manualmente:

```bash
meeting-listener record
```

Pare com `Ctrl+C`.

## Artefatos gerados

Áudio bruto:

```text
data/recordings/recording-YYYYMMDD-HHMMSS.wav
```

Segmentos detectados:

```text
data/recordings/recording-YYYYMMDD-HHMMSS.segments.json
```

Transcript:

```text
data/recordings/recording-YYYYMMDD-HHMMSS.transcript.json
```

## Validação manual

1. Rode `meeting-listener record --duration 30 --log-level INFO`.
2. Fique em silêncio por alguns segundos.
3. Fale uma frase.
4. Faça uma pausa clara.
5. Fale outra frase.
6. Confirme no terminal os logs `Speech started`, `Speech segment detected` e `Transcript segment saved`.
7. Reproduza o áudio:

```bash
afplay data/recordings/<arquivo>.wav
```

8. Inspecione os JSONs:

```bash
cat data/recordings/recording-YYYYMMDD-HHMMSS.segments.json
cat data/recordings/recording-YYYYMMDD-HHMMSS.transcript.json
```

Resultado esperado:
- silêncio não vira segmento
- fala contínua gera segmento coerente
- pausas fecham segmentos
- cada segmento recebe texto transcrito
- o transcript final preserva timestamps absolutos

## Testes mínimos

Com `pip`:

```bash
pytest
```

Com `uv`:

```bash
uv run --extra dev pytest
```

Os testes cobrem:
- paths de saída
- buffer simples
- VAD por energia
- extração de WAV por segmento
- resolução do modelo padrão
- normalização de timestamps do Parakeet
- serialização das entradas do transcript

## Limitações atuais

- O VAD ainda é simples e baseado em energia.
- A primeira transcrição baixa o modelo.
- Ainda não existe sessão estruturada por execução.
- Ainda não existe export final consolidado.
