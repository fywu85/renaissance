"""Apply the decoder extensions to a clean local archive of pinned Moses."""

import hashlib
import shutil
import subprocess
import sys
import tarfile
import urllib.request
from pathlib import Path

PACKAGE = "fastBPE-0.1.0"
DIGEST = "95eef4be2689e822a918ac4eae3349cd78ca3f28af591afa421f8fac6d4cd889"
URL = "https://files.pythonhosted.org/packages/e1/37/f97181428a5d151501b90b2cebedf97c81b034ace753606a3cda5ad4e6e2/fastBPE-0.1.0.tar.gz"

here = Path(__file__).resolve().parent
native = Path(sys.argv[1]).resolve()

changes = {
    "moses/TranslationOptionCollection.cpp": ("ePos-sPos+1 <= backoff ||", "ePos-sPos+1 > backoff ||"),
    "moses/TranslationModel/CompactPT/TargetPhraseCollectionCache.h": (
        "static boost::thread_specific_ptr<CacheMap> m_phraseCache;",
        "mutable boost::thread_specific_ptr<CacheMap> m_phraseCache;",
    ),
    "moses/TranslationModel/CompactPT/TargetPhraseCollectionCache.cpp": (
        "boost::thread_specific_ptr<TargetPhraseCollectionCache::CacheMap>\nTargetPhraseCollectionCache::m_phraseCache;",
        "// Each compact dictionary owns its thread-local phrase collections.",
    ),
}
for name, (old, new) in changes.items():
    source = (native / name).read_text()
    if source.count(old) != 1:
        raise ValueError("Pinned Moses source differs: " + name)
    edited = source.replace(old, new)
    path = native / name
    if path.read_text() != edited:
        path.write_text(edited)

for folder in ["class-operations", "word-given-class", "bitext-class-lm", "bitext-orientation"]:
    (native / folder).mkdir(exist_ok=True)
    shutil.copyfile(here / (folder + ".jam"), native / folder / "Jamfile")

source = native / "moses/LM/Ken.cpp"
output = native / "bitext-class-lm/ClassKen.cpp"
original = source.read_text()
anchor = "  m_ngram.reset(new Model(file.c_str(), config));\n"
if original.count(anchor) != 1:
    raise ValueError("The pinned Moses language-model loader changed")
updated = "#include <fstream>\n" + original.replace(
    anchor, anchor + (here / "class_lm_mapping.inc").read_text()
)
if not output.exists() or output.read_text() != updated:
    output.write_text(updated)

target = native / "class-operations"
stock = native / "moses/FF/OSM-Feature"


def replace(text, before, after, count=1):
    if text.count(before) != count:
        raise ValueError(f"Unexpected native operation implementation around {before}")
    return text.replace(before, after)


header = (stock / "OpSequenceModel.h").read_text().replace("OpSequenceModel", "ClassOperations")
header = replace(header, '#include "KenOSM.h"', '#include "KenOSM.h"\n#include "OperationClasses.h"')
header = replace(
    header,
    "  std::string m_lmPath;",
    "  std::string m_lmPath, enPath, dePath;\n  OperationClasses en, de;",
)
(target / "ClassOperations.h").write_text(header)
cpp = (stock / "OpSequenceModel.cpp").read_text().replace("OpSequenceModel", "ClassOperations")
cpp = replace(
    cpp,
    "  readLanguageModel(m_lmPath.c_str());",
    '  en.Load(enPath, "E0");\n  de.Load(dePath, "D0");\n  readLanguageModel(m_lmPath.c_str());',
)
cpp = replace(
    cpp,
    '  if (key == "path") {',
    '  if (key == "en-map") {\n    enPath = value;\n  } else if (key == "de-map") {\n    dePath = value;\n  } else if (key == "path") {',
)
for name in ("targetPhrase", "target"):
    old = (
        f"    if ({name}.GetWord(i).IsOOV() && sFactor == 0 && tFactor == 0)\n"
        '      myTargetPhrase.push_back("_TRANS_SLF_");\n    else\n'
        f"      myTargetPhrase.push_back({name}.GetWord(i).GetFactor(tFactor)->GetString().as_string());"
    )
    cpp = replace(
        cpp, old, f"    myTargetPhrase.push_back(de.Get({name}.GetWord(i).GetFactor(tFactor)));"
    )
cpp = replace(
    cpp,
    "source.GetWord(i).GetFactor(sFactor)->GetString().as_string()",
    "en.Get(source.GetWord(i).GetFactor(sFactor))",
    2,
)
cpp = replace(cpp, 'return "osm";', 'return "classosm";')
(target / "ClassOperations.cpp").write_text(cpp)
for folder, header, feature in [
    ("class-operations", "OperationClasses.h", "ClassOperations"),
    ("word-given-class", "WordGivenClass.h", "WordGivenClass"),
]:
    shutil.copyfile(here / header, native / folder / header)
    factory = (native / "moses/FF/Factory.cpp").read_text()
    anchor = "  MOSES_FNAME(GlobalLexicalModel);"
    factory = replace(factory, anchor, anchor + f"\n  MOSES_FNAME({feature});")
    (native / folder / "Factory.cpp").write_text(f'#include "{feature}.h"\n' + factory)

original = native / "phrase-extract/extract-main.cpp"
target = native / "bitext-orientation/extract.cpp"
source = original.read_text()
old = '  } else {\n    orientationInfo = " | " +'
new = (
    '  }\n  if (m_options.isPhraseModel() || m_options.isHierModel()) {\n    orientationInfo += " | " +'
)
if source.count(old) != 1:
    raise ValueError("Unexpected orientation writer in the pinned Moses revision")
target.write_text(source.replace(old, new))

archive = native.parent / (PACKAGE + ".tar.gz")
if not archive.is_file():
    urllib.request.urlretrieve(URL, archive)
if hashlib.sha256(archive.read_bytes()).hexdigest() != DIGEST:
    raise ValueError("Check fastBPE 0.1.0 source archive")
with tarfile.open(archive) as bundle:
    for name in ("main.cc", "fastBPE.hpp"):
        member = bundle.getmember(f"{PACKAGE}/fastBPE/{name}")
        if not member.isfile():
            raise ValueError(name)
        (native / name).write_bytes(bundle.extractfile(member).read())
subprocess.run(
    ["g++", "-std=c++11", "-pthread", "-O3", native / "main.cc", "-o", native.parent / "bin/fastbpe"],
    check=True,
)
