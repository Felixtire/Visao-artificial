# Plano de execução: Nemotron Voice Agent (assistente por voz em português do Brasil)

> **Objetivo:** preparar um assistente pessoal por voz local/híbrido usando o
> NVIDIA Nemotron Voice Agent como camada de interação por voz (ASR + TTS +
> fluxo de conversação). **Não usaremos o AgenticSeek.**
>
> **Modo de trabalho:** inspecionar antes de alterar, implementar em etapas
> pequenas, testando cada etapa antes de avançar. Não sobrescrever
> configurações existentes.

------------------------------------------------------------------------

## 1. Resultado esperado

- **Nemotron Voice Agent:** interface de voz, captura do microfone, ASR,
  TTS e fluxo de conversação.
- **Personalidade em português do Brasil:** assistente que guia e responde
  em português brasileiro.
- **Base de conhecimento pessoal (fase posterior, opcional):** RAG com
  documentos do usuário. Não implementar memória fictícia.

O Nemotron roda como serviço independente. Não fundir ambientes Docker de
outros projetos.

## 2. Ambiente conhecido e restrições

- Windows 11 Pro, em português.
- PowerShell 5.1 (disponível no Windows; `pwsh` não está no Git Bash).
- Docker Desktop e Docker Compose.
- GPU NVIDIA GeForce RTX 4050 Laptop, ~6 GB VRAM.
- Memória RAM ~16 GB.

### Decisão de hardware

Começar com o perfil **Cloud/API** do Nemotron Voice Agent. Não carregar
localmente modelos grandes de ASR, LLM ou TTS na RTX 4050 de 6 GB.

A chave da NVIDIA deve ser obtida pelo próprio usuário em
[NVIDIA Build](https://build.nvidia.com/) e inserida localmente no `.env`.
**Nunca pedir para o usuário colar a chave no chat, nunca gravá-la no Git
e nunca imprimi-la nos logs.**

## 3. Regras obrigatórias para a IA executora

1. Inspecionar antes de alterar (pastas, README, `.env.example`,
   `docker-compose.yml`/`compose.yaml`, versões instaladas).
2. Preservar o que já funciona (não apagar containers, volumes, imagens,
   bancos, configurações).
3. Não presumir integração nativa com AgenticSeek (não será usado).
4. Não inventar endpoints; descobrir no código/documentação.
5. Não expor serviços à internet (portas locais, sem `0.0.0.0` ou túnel
   público sem autorização explícita).
6. Segredos fora do código (`.env`, `.gitignore`, variáveis de ambiente).
7. Ações sensíveis exigem confirmação do usuário.
8. Não executar comandos destrutivos automaticamente (`down -v`, `prune`,
   remoção de volumes, exclusão de diretórios).
9. Trabalhar em etapas verificáveis; mostrar o que foi feito ao final de
   cada etapa.
10. Não alegar sucesso sem evidência (logs, health checks, HTTP, teste de
   áudio).
11. Documentar alterações (backup dos arquivos alterados, registro de
   novos/modificados).
12. Respeitar licenças, custos, cotas e termos dos provedores.

------------------------------------------------------------------------

## 4. Etapa 0: diagnóstico do ambiente (CONCLUÍDA)

| Item | Valor |
|------|-------|
| Projeto óculos (atual) | `C:\Users\warli\Documents\Vision_ia\Vis-o-Artificial\oculos-assistivos-mvp` |
| Plano | `monitoramento/plano_integracao_nemotron_agenticseek.md` |
| AgenticSeek | **Removido do escopo** — não será usado |
| Containers rodando | `redis` (6379), `searxng` (0.0.0.0:8083→8080) |
| Porta em uso | 8083 (searxng) — evitar conflito |
| Docker | 29.10.1 / Compose v5.8.1 |
| GPU | RTX 4050 Laptop, 6 GB VRAM, CUDA 13.4 |
| PowerShell | `pwsh` não disponível no Git Bash; usar PowerShell 5.1 nativo do Windows |
| Nemotron Voice Agent | Clonado em `C:\Users\warli\Desktop\AI-Workspace\nemotron-voice-agent` (feito) |

## 5. Etapa 1: obter e preparar o Nemotron Voice Agent (EM ANDAMENTO)

- Repositório clonado:
  `C:\Users\warli\Desktop\AI-Workspace\nemotron-voice-agent`
- Próximas ações:
  1. Inspecionar `docker-compose.yml`/`compose.yaml`, `.env.example`, README e
     docs para confirmar perfil Compose, portas e variáveis de ambiente.
  2. Criar `.env` a partir do `.env.example` **sem sobrescrever se já existir**.
  3. Verificar se `.env` está no `.gitignore`.
  4. Subir o perfil adequado (ex.: `generic-assistant` ou equivalente na
     versão clonada) com `docker compose --profile <perfil> up -d`.
  5. Confirmar containers sem erro, interface web local, microfone e
     conversa de teste.

### Critério de conclusão Etapa 1

- Containers iniciam sem erro.
- Interface web abre localmente.
- Microfone reconhecido.
- Usuário consegue falar e receber resposta de voz.
- Logs não revelam segredos.

## 6. Etapa 2: personalidade em português do Brasil

Configurar o prompt do assistente em português brasileiro:

> Você é um assistente pessoal por voz, que conversa em português brasileiro.
> Seja claro, objetivo e natural na fala. Nunca invente detalhes. Se não
> encontrar informação, diga isso claramente. Peça confirmação antes de
> ações sensíveis. Não revele chaves, tokens ou dados privados.

Adaptar ao mecanismo real do Nemotron (prompt do sistema, instruções de
fluxo de conversação, etc.).

## 7. Etapa 3: base de conhecimento pessoal (RAG) — fase posterior

Opcional, depois de voz funcionando. Estrutura:
`knowledge-base/{profile,studies,projects,infrastructure,reference}`.
Não indexar `.env`, tokens, senhas, chaves SSH.

## 8. Critérios de aceite

- [ ] Nemotron Voice Agent funciona sozinho.
- [ ] Interface web local acessível.
- [ ] Conversa por voz em português do Brasil funciona.
- [ ] Erros e timeouts tratados.
- [ ] Operações sensíveis exigem confirmação.
- [ ] Segredos não aparecem no Git ou nos logs.
- [ ] Serviço pode ser iniciado e parado individualmente.
- [ ] Documentação de instalação, inicialização, parada e diagnóstico.

## 9. Relatório final

Ao terminar: arquitetura, arquivos criados/alterados, comandos executados,
portas, testes com evidências, como iniciar/parar, limitações e
pendências do usuário (chave da NVIDIA).

------------------------------------------------------------------------

**Pendência do usuário:** chave da NVIDIA API Key (build.nvidia.com) — o
usuário insere localmente no `.env` quando estiver pronto. Não colar no chat.
