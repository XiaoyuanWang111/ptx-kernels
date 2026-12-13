"""The documents must match the files they quote and the scripts behind their tables.

Checked in README.md and every document in docs/:
- every excerpt "`path`, lines A-B:" followed by a ```ptx block equals those lines;
- every citation "`code` (`path:N`)" names code that is on line N of path;
- every bare citation `path:N` or `path:N-M` points at lines that exist;
- every repository path written in backticks exists;
- every table between <!-- begin tool --> and <!-- end tool --> equals the tool's output;
- every WALKTHROUGH row matches its line, and no instruction line of the entry is missing;
- the example in README.md prints what its comment says, and the fault it quotes is the
  interpreter's message.
Plus the facts about the Triton files that COMPARISON.md states without a quote.
"""

import functools
import importlib
import re

import pytest

from harness.specs import ROOT, all_cases

DOCS = ["README.md"] + sorted(f"docs/{p.name}" for p in (ROOT / "docs").glob("*.md"))
REPO_PATH = r"(?:kernels|triton_ref|ptxsim|tests|harness|gpu|tools|docs)/[\w./-]+|run_gpu\.py|LICENSE|README\.md"


def text(rel):
    return (ROOT / rel).read_text(encoding="utf-8")


def lines(rel):
    return text(rel).splitlines()


def code(line):
    return " ".join(re.sub(r"//.*", "", line).split())


@functools.lru_cache(maxsize=None)
def tool_output(tool):
    return importlib.import_module(tool[:-3].replace("/", ".")).render()


@pytest.mark.parametrize("doc", DOCS)
def test_excerpts_equal_the_quoted_lines(doc):
    found = re.findall(r"^`([^`]+)`, lines? (\d+)(?:-(\d+))?:\n\n```ptx\n(.*?)\n```", text(doc), re.M | re.S)
    assert found or doc != "docs/COMPARISON.md"
    for path, a, b, body in found:
        a, b = int(a), int(b or a)
        assert body.splitlines() == lines(path)[a - 1:b], f"{doc}: {path} {a}-{b}"


@pytest.mark.parametrize("doc", DOCS)
def test_cited_code_is_on_the_cited_line(doc):
    found = re.findall(r"`([^`]+)` \(`(" + REPO_PATH + r"):(\d+)`\)", text(doc))
    assert found or doc not in ("README.md", "docs/COMPARISON.md")
    for snippet, path, n in found:
        line = lines(path)[int(n) - 1]
        assert " ".join(snippet.split()) in " ".join(line.split()), f"{doc}: {path}:{n} is {line!r}"


@pytest.mark.parametrize("doc", DOCS)
def test_cited_lines_exist(doc):
    for path, a, b in re.findall(r"`(" + REPO_PATH + r"):(\d+)(?:-(\d+))?`", text(doc)):
        a, b = int(a), int(b or a)
        assert 1 <= a <= b <= len(lines(path)), f"{doc}: {path}:{a}-{b}"


@pytest.mark.parametrize("doc", DOCS)
def test_repository_paths_exist(doc):
    for path in re.findall(r"`(" + REPO_PATH + r")(?::\d+(?:-\d+)?)?`", text(doc)):
        assert (ROOT / path.rstrip("/")).exists(), f"{doc}: {path}"


@pytest.mark.parametrize("doc", DOCS)
def test_generated_tables_match_their_tools(doc):
    for tool, body in re.findall(r"<!-- begin (\S+) -->\n(.*?)\n<!-- end \1 -->", text(doc), re.S):
        assert body == tool_output(tool), f"{doc}: rerun {tool} and paste its output"


def _entry_instruction_lines(rel):
    src = lines(rel)
    start = next(i for i, l in enumerate(src) if l.strip() == "{")
    end = max(i for i, l in enumerate(src) if l.strip() == "}")
    return {i + 1 for i in range(start + 1, end)
            if code(src[i]) and not code(src[i]).startswith(".") and not code(src[i]).endswith(":")}


@pytest.mark.parametrize("rel", ["kernels/vec_add_v4.ptx", "kernels/layernorm_rows.ptx"])
def test_walkthrough_covers_every_instruction(rel):
    doc = text("docs/WALKTHROUGH.md")
    section = doc.split(f"## `{rel}`", 1)[1].split("\n## ", 1)[0]
    rows = re.findall(r"^\| (\d+) \| `([^`]*)` \|", section, re.M)
    src = lines(rel)
    for n, instr in rows:
        assert instr == code(src[int(n) - 1]), f"{rel}:{n}"
    assert [int(n) for n, _ in rows] == sorted(_entry_instruction_lines(rel))


TRITON = sorted((ROOT / "triton_ref" / "ptx").glob("*.sm75.ptx"))


@pytest.mark.parametrize("sm75", [p for p in TRITON if (p.parent / p.name.replace("sm75", "sm90")).exists()],
                         ids=lambda p: p.name)
def test_sm90_files_differ_from_sm75_only_in_the_target(sm75):
    a = sm75.read_text(encoding="utf-8").splitlines()
    b = (sm75.parent / sm75.name.replace("sm75", "sm90")).read_text(encoding="utf-8").splitlines()
    assert len(a) == len(b)
    assert [i + 1 for i, (x, y) in enumerate(zip(a, b)) if x != y] == [2, 9, 10]


@pytest.mark.parametrize("path", TRITON, ids=lambda p: p.name)
def test_triton_entries_fix_the_block_size_and_carry_two_unused_pointers(path):
    src = path.read_text(encoding="utf-8")
    assert ".reqntid 128" in src and "%ntid" not in src
    params = re.findall(r"\.param [^\n]*?(\w+_param_\d+)", src)
    for name in params[-2:]:
        assert src.count(name) == 1, f"{name} is used in {path.name}"


def test_layernorm_strings_decode_as_stated():
    src = lines("triton_ref/ptx/layernorm_rows.sm75.ptx")
    decoded = [bytes(int(v) for v in re.search(r"\{([^}]*)\}", src[n - 1]).group(1).split(",")).decode()
               for n in (15, 16)]
    assert decoded == ["__CUDA_FTZ", "__CUDA_PREC_SQRT"]


def test_readme_numbers_match_their_sources():
    readme = text("README.md")
    assert f"{len(all_cases())} cases with exact references" in readme
    from test_mutations import MUTATIONS

    interpreter = text("docs/INTERPRETER.md")
    for *_, failing, total in MUTATIONS:
        assert f"{failing} of {total} " in interpreter
    lanes = tool_output("tools/triton_var_lanes.py")
    warps = re.search(r"^(\d+) warps", lanes).group(1)
    split, control = (int(v) for v in re.findall(r"^\| [^|]+ \| (\d+) \|", lanes, re.M))
    assert f"{split} of {warps} random warps" in readme and f"{control} of {warps}" in readme


def _readme_example():
    return re.search(r"```python\n(.*?)\n```", text("README.md"), re.S).group(1)


def test_readme_example_prints_what_its_comment_says(capsys, monkeypatch):
    monkeypatch.chdir(ROOT)
    example = _readme_example()
    exec(compile(example, "README.md", "exec"), {})
    assert f"# {capsys.readouterr().out.strip()}" in example


def test_readme_fault_is_the_interpreters_message(monkeypatch):
    import ptxsim

    monkeypatch.chdir(ROOT)
    example = _readme_example()
    assert example.count("np.uint32(8)") == 1
    with pytest.raises(ptxsim.MemoryFault) as fault:
        exec(compile(example.replace("np.uint32(8)", "np.uint32(9)"), "README.md", "exec"), {})
    assert f"MemoryFault: {fault.value}" in " ".join(text("README.md").split())
