#!/bin/bash

# Colors for output
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

show_help() {
    echo -e "${BLUE}═══════════════════════════════════════════════════${NC}"
    echo -e "${BLUE}  ML Learning Vault - Advanced Search Tool${NC}"
    echo -e "${BLUE}═══════════════════════════════════════════════════${NC}"
    echo ""
    echo "Usage: ./search.sh [OPTIONS] QUERY"
    echo ""
    echo -e "${YELLOW}Search Options:${NC}"
    echo "  -t TAGS       Search by tags (comma-separated)"
    echo "  -c CATEGORY   Search by category/domain"
    echo "  -s STATUS     Search by status (Complete, WIP, Archived)"
    echo "  -type TYPE    Search by type (Tutorial, Project, Implementation)"
    echo "  -h, --help    Show this help message"
    echo ""
    echo -e "${YELLOW}Examples:${NC}"
    echo "  ./search.sh DQN"
    echo "  ./search.sh -t 'RL,PyTorch'"
    echo "  ./search.sh -t 'Games'"
    echo "  ./search.sh -c 'Reinforcement Learning'"
    echo "  ./search.sh -type Tutorial"
    echo "  ./search.sh -s Complete"
    echo ""
    echo -e "${YELLOW}Available Categories:${NC}"
    echo "  - Deep Learning"
    echo "  - Reinforcement Learning"
    echo "  - LLM & Agents"
    echo "  - Neural ODEs"
    echo "  - Hyperparameter Optimization"
    echo "  - Libraries & Tutorials"
    echo "  - Programming Fundamentals"
    echo ""
    echo -e "${YELLOW}Common Tags:${NC}"
    echo "  RL, DL, LLM, PyTorch, TensorFlow, Games, Agents,"
    echo "  HyperOpt, NODE, MCTS, DQN, PPO, TD3, CrewAI"
}

# Check if CATALOG.md exists
if [ ! -f "CATALOG.md" ]; then
    echo -e "${RED}Error: CATALOG.md not found in current directory${NC}"
    echo "Make sure you're in the ml-learning-vault root directory"
    exit 1
fi

# Show help
if [ "$1" == "-h" ] || [ "$1" == "--help" ] || [ -z "$1" ]; then
    show_help
    exit 0
fi

# Function to format and display results
display_results() {
    local results="$1"
    local count=$(echo "$results" | grep -v "^$" | wc -l)

    if [ $count -eq 0 ]; then
        echo -e "${YELLOW}No results found${NC}"
        return
    fi

    echo -e "${GREEN}Found $count result(s):${NC}"
    echo ""
    echo "$results"
}

# Parse arguments and search
case "$1" in
    -t)
        echo -e "${BLUE}Searching by tags: ${YELLOW}$2${NC}"
        echo ""
        results=$(grep -i "$2" CATALOG.md | grep "^|" | grep -v "Project.*Type.*Tags" | grep -v "^$")
        display_results "$results"
        ;;
    -c)
        echo -e "${BLUE}Searching in category: ${YELLOW}$2${NC}"
        echo ""
        # Search in section headers and their content
        results=$(awk -v cat="$2" 'BEGIN{IGNORECASE=1; found=0}
            /^## / {found=0}
            $0 ~ cat {found=1}
            found && /^\|/ && !/Project.*Type.*Tags/ {print}' CATALOG.md)
        display_results "$results"
        ;;
    -s)
        echo -e "${BLUE}Searching by status: ${YELLOW}$2${NC}"
        echo ""
        results=$(awk -F'|' -v status="$2" 'BEGIN{IGNORECASE=1}
            $5 ~ status && /^\|/ && !/Project.*Type.*Tags/ {print}' CATALOG.md)
        display_results "$results"
        ;;
    -type)
        echo -e "${BLUE}Searching by type: ${YELLOW}$2${NC}"
        echo ""
        results=$(awk -F'|' -v type="$2" 'BEGIN{IGNORECASE=1}
            $3 ~ type && /^\|/ && !/Project.*Type.*Tags/ {print}' CATALOG.md)
        display_results "$results"
        ;;
    *)
        echo -e "${BLUE}General search for: ${YELLOW}$1${NC}"
        echo ""
        results=$(grep -i "$1" CATALOG.md | grep "^|" | grep -v "Project.*Type.*Tags" | grep -v "^$")
        display_results "$results"
        ;;
esac

echo ""
echo -e "${GREEN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
echo -e "${GREEN}Tip: Use './search.sh -h' for more search options${NC}"
echo -e "${GREEN}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
