#!/bin/bash

if command -v "claude" >/dev/null 2>&1; then
	echo "claude code already install"
else
	echo "install claude code"
	curl -fsSL https://claude.ai/install.sh | bash
	echo "alias clauded='claude --dangerously-skip-permissions'" >> ~/.bashrc
fi

if command -v "codex" >/dev/null 2>&1; then
	echo "codex is already installed"
else
	echo "install codex"
	curl -o- https://raw.githubusercontent.com/nvm-sh/nvm/v0.40.4/install.sh | bash
	export NVM_DIR="$HOME/.nvm"
        [ -s "$NVM_DIR/nvm.sh" ] && \. "$NVM_DIR/nvm.sh"  # This loads nvm
        [ -s "$NVM_DIR/bash_completion" ] && \. "$NVM_DIR/bash_completion"  # This loads nvm bash_completion
	nvm install --lts
	npm i -g @openai/codex
	echo "alias codexd='codex --dangerously-bypass-approvals-and-sandbox'" >> ~/.bashrc
fi

if command -v "agy" >/dev/null 2>&1; then
        echo "antigravity cli is already installed"
else
        echo "install antigravity cli"
	curl -fsSL https://antigravity.google/cli/install.sh | bash
	echo "alias agyd='agy --dangerously-skip-permissions'" >> ~/.bashrc
fi

if command -v "omp" >/dev/null 2>&1; then
        echo "omp is already installed"
else
        read -p "Do you want to install omp? (y/N): " response
        case "$response" in
                [yY][eE][sS]|[yY])
                        echo "install omp"
			curl -fsSL https://omp.sh/install | sh
                        ;;
                *)
                        echo "Skipping omp installation."
                        ;;
        esac
fi

if command -v "opencode2" >/dev/null 2>&1; then
        echo "opencode v2 is already installed"
else
        read -p "Do you want to install opencode v2? (y/N): " response
        case "$response" in
                [yY][eE][sS]|[yY])
                        echo "install opencode v2"
			curl -fsSL https://opencode.ai/v2/install | bash
                        ;;
                *)
                        echo "Skipping opencode v2 installation."
                        ;;
        esac
fi

if command -v "herdr-app" >/dev/null 2>&1; then
	echo "herdr-app is installed"
else
        read -p "Do you want to install herdr? (y/N): " response
        case "$response" in
                [yY][eE][sS]|[yY])
			echo "install herdr-app and herdr-core"
			curl -fsSL https://releases.herdr.dev/app/install.sh | sh
			cp -f herdr/keys.json ~/.config/herdr-app/keys.json
                        ;;
                *)
                        echo "Skipping herdr installation."
                        ;;
        esac
fi

if command -v "brainstorm" >/dev/null 2>&1; then
        echo "brainstorm is already installed"
else
        read -p "Do you want to install brainstorm (needs herdr)? (y/N): " response
        case "$response" in
                [yY][eE][sS]|[yY])
                        echo "install brainstorm"
			./brainstorm/setup.sh
                        ;;
                *)
                        echo "Skipping brainstorm installation."
                        ;;
        esac
fi

if command -v "ollama" >/dev/null 2>&1; then
        echo "ollama is already installed"
else
        read -p "Do you want to install ollama? (y/N): " response
        case "$response" in
                [yY][eE][sS]|[yY])
                        echo "install ollama"
			curl -fsSL https://ollama.com/install.sh | sh
                        ;;
                *)
                        echo "Skipping ollama installation."
                        ;;
        esac
fi

mkdir -p ~/bin
cp -f update-ai.sh ~/bin/
