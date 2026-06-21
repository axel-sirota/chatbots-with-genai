#!/usr/bin/env python3
"""
Comprehensive Jupyter Notebook Validation Script
Validates exercise and solution notebooks for "Let's Build It: Chatbots with
Generative AI" (the medical-knowledge chatbot course).

This course is RECORDED on camera. Every teaching code cell ships as a bare
`# None` placeholder that the instructor fills live; the solution notebook holds
the filled, runnable reference and is cell-for-cell identical to the exercise
except for those teaching cells. There are no lab tiers, no `# YOUR CODE`
markers, and no student safety-net cells.

A "teaching cell" is a code cell whose only content is comments (lead-in `#`
lines plus the operative `# None`) - it has NO executable statement. Setup cells
(pip install, imports, OpenAI client, getpass, dataset load) are NOT teaching
cells: they contain executable code and must stay fully runnable in BOTH
notebooks.

Usage:
    python validate_notebooks.py exercises/topic_04_retrieval/topic_04_retrieval.ipynb --type exercise
    python validate_notebooks.py solutions/topic_04_retrieval/topic_04_retrieval.ipynb --type solution
    python validate_notebooks.py --pair exercises/.../nb.ipynb solutions/.../nb.ipynb
    python validate_notebooks.py exercises/.../nb.ipynb --requirements
"""

import json
import sys
import ast
import argparse
from pathlib import Path
from typing import List, Set, Optional

# Color codes for terminal output
class Colors:
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    RED = '\033[91m'
    BLUE = '\033[94m'
    RESET = '\033[0m'
    BOLD = '\033[1m'

# Import name to package name mapping
IMPORT_TO_PACKAGE = {
    'sklearn': 'scikit-learn',
    'cv2': 'opencv-python',
    'PIL': 'Pillow',
    'yaml': 'PyYAML',
    'dotenv': 'python-dotenv',
    'faiss': 'faiss-cpu',
    'datasets': 'datasets',
    'transformers': 'transformers',
    'peft': 'peft',
    'langgraph': 'langgraph',
    'openai': 'openai',
}

# Characters that mark AI-generated typography (forbidden in cell source).
BANNED_CHARS = [('—', 'em dash'), ('–', 'en dash'), ('×', 'unicode multiplication')]


def cell_source(cell: dict) -> str:
    """Extract source from a cell as a single string."""
    source = cell.get('source', [])
    if isinstance(source, list):
        return ''.join(source)
    return source


def is_blank_none(source: str) -> bool:
    """
    True if the code cell has NO executable statement - only comment lines
    (lead-in `#` lines and the operative `# None`). This is the shape of an
    exercise teaching cell. A cell with any non-comment, non-blank line is NOT
    blank (it has real code).
    """
    saw_none = False
    for raw in source.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith('#'):
            if line.replace(' ', '').lower() == '#none':
                saw_none = True
            continue
        # A non-blank, non-comment line means executable code is present.
        return False
    return saw_none


def is_setup_cell(source: str) -> bool:
    """
    Heuristic: a setup cell is runnable scaffolding (install / imports / client /
    getpass / dataset load), NOT a teaching cell. Detected by shell-magic installs
    or by containing import / client / getpass / load_dataset statements.
    """
    lowered = source.lower()
    if '!pip' in lowered or 'pip install' in lowered:
        return True
    markers = ('import ', 'from ', 'getpass', 'load_dataset', 'openai(', 'client =', 'boto3')
    for line in source.splitlines():
        stripped = line.strip()
        # Jupyter/Colab line or cell magics (!shell, %magic, %%cellmagic) are
        # runnable scaffolding, not a # None teaching cell.
        if stripped.startswith('!') or stripped.startswith('%'):
            return True
        if stripped.startswith('import ') or stripped.startswith('from '):
            return True
        if any(m in stripped.lower() for m in markers):
            return True
    return False


class NotebookValidator:
    """Main validator class for Jupyter notebooks."""

    def __init__(self, notebook_path: Path):
        self.path = notebook_path
        self.notebook = None
        self.cells = []
        self.errors = []
        self.warnings = []
        self.load_notebook()

    def load_notebook(self):
        try:
            with open(self.path, 'r', encoding='utf-8') as f:
                self.notebook = json.load(f)
                self.cells = self.notebook.get('cells', [])
        except Exception as e:
            self.errors.append(f"Failed to load notebook: {e}")

    def _header(self, title: str):
        print(f"\n{Colors.BLUE}{'='*70}{Colors.RESET}")
        print(f"{Colors.BLUE}{title}{Colors.RESET}")
        print(f"{Colors.BLUE}{'='*70}{Colors.RESET}\n")

    def validate_syntax(self) -> bool:
        """Validate Python syntax in all code cells. A bare `# None` is a comment - valid Python."""
        self._header("Validating Python Syntax")
        syntax_errors = []
        for i, cell in enumerate(self.cells):
            if cell.get('cell_type') != 'code':
                continue
            cell_num = i + 1
            source = cell_source(cell)
            if not source.strip():
                continue
            # A cell magic (%%...) on the first non-blank line means the cell body
            # is not plain Python (e.g. %%writefile, %%bash) - skip syntax check.
            first = next((l for l in source.splitlines() if l.strip()), '')
            if first.strip().startswith('%%'):
                continue
            # Strip line magics (!shell, %magic) before parsing the rest as Python.
            stripped_source = '\n'.join(
                '' if l.strip().startswith('!') or l.strip().startswith('%') else l
                for l in source.splitlines()
            )
            if not stripped_source.strip():
                continue
            try:
                ast.parse(stripped_source)
                print(f"{Colors.GREEN}OK{Colors.RESET} Cell {cell_num}: valid syntax")
            except (SyntaxError, IndentationError) as e:
                msg = f"Cell {cell_num}: syntax error - {e.msg} at line {e.lineno}"
                syntax_errors.append(msg)
                print(f"{Colors.RED}FAIL{Colors.RESET} {msg}")
            except Exception:
                print(f"{Colors.YELLOW}WARN{Colors.RESET}  Cell {cell_num}: skipped (incomplete block)")
        self.errors.extend(syntax_errors)
        ok = not syntax_errors
        print(f"\n{Colors.GREEN}All code cells parse.{Colors.RESET}" if ok
              else f"\n{Colors.RED}{len(syntax_errors)} syntax error(s).{Colors.RESET}")
        return ok

    def _teaching_cells(self):
        """Yield (cell_num, source) for code cells that are teaching cells (blank # None or filled, but NOT setup)."""
        for i, cell in enumerate(self.cells):
            if cell.get('cell_type') != 'code':
                continue
            source = cell_source(cell)
            if not source.strip():
                continue
            if is_setup_cell(source):
                continue
            yield i + 1, source

    def validate_exercise_blank(self) -> bool:
        """Every teaching code cell in the exercise must be a bare `# None` (genuinely blank)."""
        self._header("Validating Exercise Teaching Cells (bare # None)")
        issues = []
        teaching = 0
        for cell_num, source in self._teaching_cells():
            teaching += 1
            if is_blank_none(source):
                print(f"{Colors.GREEN}OK{Colors.RESET} Cell {cell_num}: bare # None")
            else:
                issue = f"Cell {cell_num}: teaching cell is NOT a bare # None (solution may have leaked)"
                issues.append(issue)
                print(f"{Colors.RED}FAIL{Colors.RESET} {issue}")
        if teaching == 0:
            self.warnings.append("No teaching cells detected (every code cell looks like setup).")
            print(f"\n{Colors.YELLOW}WARN: no teaching cells detected.{Colors.RESET}")
            return True
        self.errors.extend(issues)
        print(f"\n{Colors.GREEN}All {teaching} teaching cells are bare # None.{Colors.RESET}" if not issues
              else f"\n{Colors.RED}{len(issues)} teaching cell(s) not blank.{Colors.RESET}")
        return not issues

    def validate_solution_filled(self) -> bool:
        """Every teaching code cell in the solution must be FILLED and runnable (no bare # None left)."""
        self._header("Validating Solution Teaching Cells (filled + runnable)")
        issues = []
        teaching = 0
        for cell_num, source in self._teaching_cells():
            teaching += 1
            if is_blank_none(source):
                issue = f"Cell {cell_num}: solution teaching cell is still a bare # None (not filled)"
                issues.append(issue)
                print(f"{Colors.RED}FAIL{Colors.RESET} {issue}")
            else:
                print(f"{Colors.GREEN}OK{Colors.RESET} Cell {cell_num}: filled")
        if teaching == 0:
            self.warnings.append("No teaching cells detected in solution.")
            print(f"\n{Colors.YELLOW}WARN: no teaching cells detected.{Colors.RESET}")
            return True
        self.errors.extend(issues)
        print(f"\n{Colors.GREEN}All {teaching} teaching cells filled.{Colors.RESET}" if not issues
              else f"\n{Colors.RED}{len(issues)} teaching cell(s) still blank.{Colors.RESET}")
        return not issues

    def validate_ai_tells(self) -> bool:
        """No em/en dashes, Unicode multiplication, or bare --- separators in cell source."""
        self._header("AI-tells Scan")
        hits = []
        for i, cell in enumerate(self.cells):
            source = cell_source(cell)
            for ch, name in BANNED_CHARS:
                if ch in source:
                    line = next((l for l in source.splitlines() if ch in l), '')
                    hits.append(f"Cell {i+1} ({cell.get('cell_type')}): {name} -> {line.strip()[:80]}")
            if cell.get('cell_type') == 'markdown':
                for j, line in enumerate(source.splitlines()):
                    if line.strip() == '---':
                        hits.append(f"Cell {i+1} (markdown): bare --- separator on line {j}")
        if hits:
            self.errors.extend(hits)
            print(f"{Colors.RED}AI-tells found:{Colors.RESET}")
            for h in hits:
                print(f"  {h}")
            return False
        print(f"{Colors.GREEN}AI-tells scan: clean.{Colors.RESET}")
        return True

    def extract_imports(self) -> Set[str]:
        imports = set()
        for cell in self.cells:
            if cell.get('cell_type') != 'code':
                continue
            for line in cell_source(cell).split('\n'):
                line = line.strip()
                if line.startswith('import ') or line.startswith('from '):
                    imports.add(line)
        return imports

    def generate_requirements(self, output_path: Optional[Path] = None) -> List[str]:
        self._header("Generating Requirements")
        packages = set()
        stdlib = {'sys', 'os', 'json', 're', 'time', 'pathlib', 'typing', 'ast',
                  'argparse', 'collections', 'itertools', 'functools', 'io', 'getpass'}
        for stmt in self.extract_imports():
            if stmt.startswith('import '):
                module = stmt.split()[1].split('.')[0].split(' as ')[0]
            elif stmt.startswith('from '):
                module = stmt.split()[1].split('.')[0]
            else:
                continue
            if module in stdlib:
                continue
            packages.add(IMPORT_TO_PACKAGE.get(module, module))
        requirements = sorted(packages)
        print("Required packages:")
        for pkg in requirements:
            print(f"  - {pkg}")
        if output_path:
            with open(output_path, 'w') as f:
                f.write('\n'.join(requirements) + '\n')
            print(f"\n{Colors.GREEN}Requirements written to {output_path}{Colors.RESET}")
        return requirements

    def print_summary(self):
        print(f"\n{Colors.BOLD}{'='*70}{Colors.RESET}")
        print(f"{Colors.BOLD}Validation Summary{Colors.RESET}")
        print(f"{Colors.BOLD}{'='*70}{Colors.RESET}\n")
        print(f"Notebook: {self.path.name}")
        print(f"Total cells: {len(self.cells)}")
        print(f"Code cells: {sum(1 for c in self.cells if c.get('cell_type') == 'code')}")
        print(f"Markdown cells: {sum(1 for c in self.cells if c.get('cell_type') == 'markdown')}")
        if self.errors:
            print(f"\n{Colors.RED}Errors: {len(self.errors)}{Colors.RESET}")
            for e in self.errors:
                print(f"  - {e}")
        else:
            print(f"\n{Colors.GREEN}No errors found.{Colors.RESET}")
        if self.warnings:
            print(f"\n{Colors.YELLOW}Warnings: {len(self.warnings)}{Colors.RESET}")
            for w in self.warnings:
                print(f"  - {w}")


def validate_paired_notebooks(exercise_path: Path, solution_path: Path) -> bool:
    """
    Exercise and solution must be cell-for-cell identical EXCEPT teaching cells:
    same cell count, same cell types, identical source for every non-teaching
    cell. Teaching cells must be bare `# None` in the exercise and filled in the
    solution.
    """
    print(f"\n{Colors.BLUE}{'='*70}{Colors.RESET}")
    print(f"{Colors.BLUE}Validating Paired Notebooks (cell-for-cell){Colors.RESET}")
    print(f"{Colors.BLUE}{'='*70}{Colors.RESET}\n")

    with open(exercise_path) as f:
        ex_cells = json.load(f).get('cells', [])
    with open(solution_path) as f:
        sol_cells = json.load(f).get('cells', [])

    issues = []

    if len(ex_cells) != len(sol_cells):
        issues.append(f"Cell count mismatch: exercise {len(ex_cells)}, solution {len(sol_cells)}")
        print(f"{Colors.RED}FAIL{Colors.RESET} {issues[-1]}")
    else:
        print(f"{Colors.GREEN}OK{Colors.RESET} Cell count matches: {len(ex_cells)} cells")

    for i in range(min(len(ex_cells), len(sol_cells))):
        ex, sol = ex_cells[i], sol_cells[i]
        n = i + 1
        if ex.get('cell_type') != sol.get('cell_type'):
            issues.append(f"Cell {n}: type mismatch ({ex.get('cell_type')} vs {sol.get('cell_type')})")
            print(f"{Colors.RED}FAIL{Colors.RESET} {issues[-1]}")
            continue
        ex_src, sol_src = cell_source(ex), cell_source(sol)
        if ex.get('cell_type') != 'code':
            if ex_src != sol_src:
                issues.append(f"Cell {n}: markdown differs between exercise and solution")
                print(f"{Colors.RED}FAIL{Colors.RESET} {issues[-1]}")
            continue
        # Code cell: teaching cell (differs) or shared cell (identical)?
        if ex_src == sol_src:
            # Shared (setup or identical) cell - fine.
            continue
        # They differ -> must be a teaching cell: exercise blank, solution filled.
        if not is_blank_none(ex_src):
            issues.append(f"Cell {n}: differs but exercise side is not a bare # None")
            print(f"{Colors.RED}FAIL{Colors.RESET} {issues[-1]}")
        elif is_blank_none(sol_src):
            issues.append(f"Cell {n}: exercise is # None but solution is also blank (not filled)")
            print(f"{Colors.RED}FAIL{Colors.RESET} {issues[-1]}")
        else:
            print(f"{Colors.GREEN}OK{Colors.RESET} Cell {n}: teaching cell (# None -> filled)")

    if issues:
        print(f"\n{Colors.RED}Paired validation FAILED: {len(issues)} issue(s){Colors.RESET}")
        return False
    print(f"\n{Colors.GREEN}Paired validation PASSED.{Colors.RESET}")
    return True


def main():
    parser = argparse.ArgumentParser(
        description="Validate Jupyter notebooks for the medical-knowledge chatbot course",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python validate_notebooks.py exercises/topic_04_retrieval/topic_04_retrieval.ipynb --type exercise
  python validate_notebooks.py solutions/topic_04_retrieval/topic_04_retrieval.ipynb --type solution
  python validate_notebooks.py --pair exercises/topic_04_.../nb.ipynb solutions/topic_04_.../nb.ipynb
  python validate_notebooks.py exercises/topic_04_.../nb.ipynb --requirements
        """,
    )
    parser.add_argument('notebook', nargs='?', type=Path, help='Path to notebook file')
    parser.add_argument('--type', choices=['exercise', 'solution'], help='Notebook type to validate')
    parser.add_argument('--pair', nargs=2, type=Path, metavar=('EXERCISE', 'SOLUTION'),
                        help='Validate paired exercise and solution notebooks')
    parser.add_argument('--requirements', action='store_true', help='Generate requirements.txt')
    args = parser.parse_args()

    if args.pair:
        ex, sol = args.pair
        for p in (ex, sol):
            if not p.exists():
                print(f"{Colors.RED}Notebook not found: {p}{Colors.RESET}")
                sys.exit(1)
        sys.exit(0 if validate_paired_notebooks(ex, sol) else 1)

    if not args.notebook:
        parser.print_help()
        sys.exit(1)
    if not args.notebook.exists():
        print(f"{Colors.RED}Notebook not found: {args.notebook}{Colors.RESET}")
        sys.exit(1)

    v = NotebookValidator(args.notebook)
    if v.errors:
        print(f"{Colors.RED}Failed to load notebook{Colors.RESET}")
        sys.exit(1)

    all_passed = True
    all_passed &= v.validate_syntax()
    all_passed &= v.validate_ai_tells()
    if args.type == 'exercise':
        all_passed &= v.validate_exercise_blank()
    elif args.type == 'solution':
        all_passed &= v.validate_solution_filled()
    if args.requirements:
        v.generate_requirements(args.notebook.parent / 'requirements.txt')

    v.print_summary()
    sys.exit(0 if all_passed else 1)


if __name__ == "__main__":
    main()
