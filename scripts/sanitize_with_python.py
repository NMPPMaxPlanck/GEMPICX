#!/usr/bin/env python3

import argparse
import fileinput
import json
import os
import pathlib
import re
import shutil
import subprocess
import tempfile
import warnings
import signal

def warning_format_no_traceback(message, category, filename, lineno, line=None):
    return f'{category.__name__}: {message}\n'

warnings.formatwarning = warning_format_no_traceback

def conservative_capitalize(arg: str) -> str:
    """
    Capitalizes but does not convert other characters to lowercase.
    """
    strlen = len(arg)
    if strlen == 0:
        return arg
    elif strlen == 1:
        return arg.upper()
    else:
        return arg[0].upper() + arg[1:]

def convert_to_camel_case(arg: str) -> str:
    """
    Converts a string to CamelCase, maintaining capitalised letters
    """
    return ''.join([conservative_capitalize(word) for word in arg.split('_')])

def convert_to_gempic_name(arg: str) -> str:
    """
    Converts filenames to 'GEMPIC_CamelCase'
    """
    gempicPrefix = re.compile('^gempic_', re.IGNORECASE)
    arg = re.sub(gempicPrefix, '', arg)
    
    arg = 'GEMPIC_' + convert_to_camel_case(arg)
    return arg

def convert_to_test_name(arg: str) -> str:
    """
    Converts filenames to 'CamelCase_test'
    """
    testSuffix = re.compile('_test$', re.IGNORECASE)
    arg = re.sub(testSuffix, '', arg)
    
    arg = convert_to_camel_case(arg) + '_test'
    return arg

def get_license(lineWidth=100) -> str:
    """ Return license text """
    licenseHead = '/' + (lineWidth - 2) * '*' +'\n'
    licenseFoot = ' ' + (lineWidth - 2) * '*' + '/\n'
    lineBegin = ' * '
    lineEnd = ' *\n'
    #SPDX header https://spdx.dev/learn/handling-license-info/#where
    licenseText = ['Copyright (c) 2021 GEMPICX',
                   'SPDX-License-Identifier: BSD-3-Clause']
    padLength = lineWidth - len(lineBegin) - len(lineEnd)
    licenseBody = [lineBegin + line.ljust(padLength) + lineEnd for line in licenseText]
    return licenseHead + ''.join(licenseBody) + licenseFoot

def is_licensed(file: pathlib.Path) -> bool:
    """ Checks the file for the license string. """
    licenseStrings = get_license().splitlines(keepends=True)
    matchIndex = 0
    with open(file, 'r') as f:
        for line in f:
            if matchIndex < len(licenseStrings):
                if line != licenseStrings[matchIndex]:
                    return False
                matchIndex += 1
            else:
                return True
    # Either nothing was found or file ends when license does. Either way:
    return matchIndex == len(licenseStrings)

def add_license(file: pathlib.Path):
    """ Adds the license string to top of file. No check for outdated license strings. """
    with open(file, 'r') as fin:
        text = fin.read()
    text = get_license() + text
    with open(file, 'w') as fout:
        fout.write(text)

def execute_git_mv(source, destination, forceMove=False):
    """
    Moves a file or folder (source) to destination using git.
    If forceMove is on, 
      the file is added before being renamed so git knows it
      the folder has an empty file added for the same purpose
        the empty file is removed afterwards.
    Returns
      a message detailing the operation performed
      a boolean describing whether or not (source) was an empty folder and thus removed
    """
    source = pathlib.Path(source).resolve()
    destination = pathlib.Path(destination).resolve()

    created_file_name=''
    if forceMove:
        if source.is_file():
            subprocess.run(f'git add {str(source)}', shell=True)
        else:
            created_file_name = '__madeBySanitizeWithPython__.txt'
            created_file=pathlib.Path(source, created_file_name)
            created_file.touch()
            subprocess.run(f'git add {str(created_file)}', shell=True)

    # The actual call
    gitmvout = subprocess.run(f'git mv {str(source)} {str(destination)}', shell=True, capture_output=True, text=True)
    if gitmvout.returncode == 0:
        msg = f'{str(source)} was moved to {str(destination)}.'
    else:
        msg = f'The command failed with the message:\t{gitmvout.stderr}'
        msg += "(You probably haven't staged your changes before running the script. This is highly recommended!)\n"
        msg += '(Alternately, you can try using the --forceMove option)'
        raise RuntimeError(msg) 

    # Clean up
    removedDir=False
    if created_file_name:
        new_created_file = destination / created_file_name
        new_created_file.unlink()
        if not os.listdir(str(destination)):
            # Directory was empty
            destination.rmdir()
            msg = f'The badly named directory {str(source)} was empty and should be gone now.'
            removedDir=True
        subprocess.run(f'git add -u {str(new_created_file)}', shell=True)
        
    return msg, removedDir

def correct_in_files(oldPattern, newPattern, fileList):
    """
    Converts occurrences of oldPattern in a given file (list) into newPattern.
    """
    if isinstance(oldPattern, str):
        oldPattern = re.compile(oldPattern)
    if isinstance(fileList, str) or isinstance(fileList, pathlib.Path):
        fileList = [pathlib.Path(fileList).resolve()]

    with fileinput.input(files=fileList, inplace=True) as input:
        for line in input:
            changedLine = re.sub(oldPattern, newPattern, line)
            print(changedLine, end='')

def find_files(globPatterns, folders=['Src', 'Testing', 'Examples'], searchMainDir=True) -> list[pathlib.Path]:
    """
    Searches folders recursively for files matching one or more glob patterns.
    If searchMainDir is True, also searches the main directory non-recursively.
    """
    if isinstance(globPatterns, str):
        globPatterns = [globPatterns]

    if isinstance(folders, str):
        folders = [folders]
    # Collect all files matching the glob patterns
    filelist = []
    for globPattern in globPatterns:
        if searchMainDir:
            filelist += list(pathlib.Path.cwd().resolve().glob(globPattern))
        for subfolder in folders:
            filelist += list(pathlib.Path(subfolder).resolve().rglob(globPattern))

    return filelist 

def fix_folders_syntax(folderNames, forceMove=False, ignoreFolderNames=["build", "install"]):
    """
    Ensure all subfolders of folderName are CamelCase
    """
    if isinstance(folderNames, str) or isinstance(folderNames, pathlib.Path):
        folderNames = [pathlib.Path(folderNames).resolve()]
    if isinstance(ignoreFolderNames, str) or isinstance(ignoreFolderNames, pathlib.Path):
        ignoreFolderNames = [ignoreFolderNames]

    for folderName in folderNames:
        for root, dirs, _ in os.walk(folderName):
            dirs[:] = [d for d in dirs if d not in ignoreFolderNames]
            for dirName in dirs:
                # Construct CamelCase name
                newName = convert_to_camel_case(dirName)
                # Restores case of the path if it was lost
                dirName = pathlib.Path(root, dirName).resolve()
                if dirName.name != newName: # The casing is wrong
                    newName = dirName.with_name(newName)
                    if newName.name in os.listdir(root): # The correctly cased folder already exists
                        tmpName = newName / ('Duplicated' + newName.name)
                        
                        # Cover the eventuality that more duplicated folders exist.
                        counter = 1
                        while tmpName.name in os.listdir(newName):
                            counter += 1
                            tmpName = newName / ('Duplicated' + newName.name + str(counter))
                        
                        gitmvout, removedDir = execute_git_mv(dirName, tmpName, forceMove)
                        if (not removedDir):
                            # A non-empty folder exists and so does the correct name. User action required.
                            msg = f'Tried to fix folder {str(dirName)} but a folder with the correct casing already exists: {str(newName)}.\n{gitmvout}'
                            raise IsADirectoryError(msg)
                    else:
                        # Two calls necessary for systems that usually don't care about case
                        tmpName = dirName.with_name('_' + dirName.name)
                        gitmvout, removedDir = execute_git_mv(dirName, tmpName, forceMove)
                        print(gitmvout)

                        if not removedDir:
                            # The wrongly cased folder was not empty and we need to continue our changes
                            gitmvout, _ = execute_git_mv(tmpName, newName, forceMove)
                            print(gitmvout)

                            # Point out the corresponding occurrences in CMakeLists.txt files
                            # Fixing these automatically is too complicated
                            occurrences = []
                            dirNamePattern = re.compile(rf'\b{dirName.name}\b')
                            for fileName in pathlib.Path.cwd().rglob('CMakeList.txt'):
                                with open(fileName) as file:
                                    for lineNum, line in enumerate(file):
                                        if dirNamePattern.match(line):
                                            occurrences.append({'lineNum': lineNum, 'fileName': str(fileName)})
                                            break
                            if occurrences:
                                warningMsg = "Remember to change the folder names the following places (if applicable):\n"
                                for occurence in occurrences:
                                    warningMsg += f"{occurence['fileName']}:{occurence['lineNum']}\n"
                                warnings.warn(warningMsg)

                            # Recurse with changed folder name
                            fix_folders_syntax(newName, forceMove)

def fix_files_syntax(folders, forceMove=False):
    """
    Ensure code files have one of the following styles
    A) GEMPIC_CamelCase.H[.in] or GEMPIC_CamelCase.cpp
    B) CamelCase_test.cpp
    C) test_aNy_StYlE.cpp (deprecated)
    D) CamelCase.H or CamelCase.cpp (for files outside Src and Testing)
    Add license to A), B) and D)
    """
    if isinstance(folders, str) or isinstance(folders, pathlib.Path):
        folders = [folders]
    
    srcFolder = pathlib.Path('Src').resolve()
    testingFolder = pathlib.Path('Testing').resolve()

    replacementMade = False
    nameCamelCase = re.compile('^[A-Z][a-zA-Z0-9]*$')
    gempicCamelCase = re.compile('^GEMPIC_[A-Z][a-zA-Z0-9]*$')
    for folderName in folders:
        folderName = pathlib.Path(folderName).resolve()
        for file in (f for f in folderName.rglob('*.H*') if ''.join(f.suffixes) in '.H.in'):
            suffix = ''.join(file.suffixes)
            stem = file.name.removesuffix(suffix)
            if stem == "GEMPICX": # Special case
                continue
            if gempicCamelCase.fullmatch(stem):
                if not is_licensed(file):
                    add_license(file)
                continue
            # Filename does not match gempic file name pattern and is in source folders
            elif (folderName.is_relative_to(srcFolder) or folderName.is_relative_to(testingFolder)):
                newStem = convert_to_gempic_name(stem)
            # Filename is outside gempic source folders and CamelCase
            elif nameCamelCase.fullmatch(stem):
                if not is_licensed(file):
                    add_license(file)
                continue
            # Filename is outside gempic source folders and not CamelCase
            else:
                newStem = convert_to_camel_case(stem)

            newName = newStem + suffix
            newIncludeName = newName.removesuffix('.in')
            oldIncludeName = file.name.removesuffix('.in')
            gitmvout, _, = execute_git_mv(file, file.with_name(newName), forceMove)
            print(gitmvout)
            replacementMade = True

            # Update #include statements accordingly
            codeFiles = find_files(['*.H', '*.H.in', '*.cpp'])
            correct_in_files(rf'(^#include ).([^">]*){oldIncludeName}[">]', rf'\1"\2{newIncludeName}"', codeFiles)
        
        testCase = re.compile('^[A-Z][a-zA-Z0-9]*_test$')
        outdatedTestCase = re.compile(r'^test\w*$')
        for file in folderName.rglob('*.cpp'):
            if file.stem == "GEMPICX": # Special case
                continue
            if gempicCamelCase.fullmatch(file.stem):
                if not is_licensed(file):
                    add_license(file)
                continue
            elif testCase.fullmatch(file.stem):
                if not is_licensed(file):
                    add_license(file)
                continue
            elif outdatedTestCase.fullmatch(file.stem):
                warnings.warn(f"The naming (and probably type) of the test file '{str(file)}' is deprecated.")
                continue
            # Make an educated guess as to the correct format
            elif folderName.resolve().is_relative_to(srcFolder):
                newName = convert_to_gempic_name(file.stem) + file.suffix
            elif folderName.resolve().is_relative_to(testingFolder):
                newName = convert_to_test_name(file.stem) + file.suffix
            # Filename is outside gempic source folders and CamelCase
            elif nameCamelCase.fullmatch(file.stem):
                if not is_licensed(file):
                    add_license(file)
                continue
            # Filename is outside gempic source folders and not CamelCase
            else:
                newName = convert_to_camel_case(file.stem) + file.suffix

            gitmvout, _, = execute_git_mv(file, file.with_name(newName), forceMove)
            print(gitmvout)
            replacementMade = True
            
            # Update CMakeLists.txt files accordingly
            cmakelistFiles = find_files(['CMakeLists.txt'])
            correct_in_files(file.name, newName, cmakelistFiles)
    
    if replacementMade:
        print("Attempted to fix the name of one or more files because the style was not one of:")
        print("A) GEMPIC_CamelCase.H or GEMPIC_CamelCase.cpp ('Src' or 'Testing' folder)")
        print("B) CamelCase_test.cpp ('Testing' folder)")
        print("C) test_aNy_StYlE.cpp (deprecated)")
        print("D) CamelCase.H or CamelCase.cpp (other folders)")

def exclude_subproject_clang_tools(subProjectFolders) -> tuple:
    """
    Renames .clang-tidy and .clang-format files in certain folders into unused.clang-...
    This is done to avoid them being used by our clang-tidy/-format processes, because the writers
    of these tools couldn't be bothered to include a mechanism to ignore specific directories ...
    Returns a tuple of two lists:
    1) The original file names
    2) The renamed file names
    """
    if not isinstance(subProjectFolders, list):
        subProjectFolders = [subProjectFolders]
    # Collect all files matching the glob patterns
    filelist = []
    for subfolder in subProjectFolders:
        filelist += list(pathlib.Path(subfolder).resolve().rglob('.clang-*'))

    oldNames = []
    newNames = []
    for file in filelist:
        oldNames += [file.absolute()]
        newFileName = file.with_name('unused'+file.name) 
        file.rename(newFileName)
        newNames += [newFileName]
    
    return oldNames, newNames
    
def undo_exclude_subproject_clang_tools(changedFileList, originalNameList):
    """
    Undoes the changes made by exclude_subproject_clang_tools
    """
    if not isinstance(changedFileList, list):
        changedFileList = [changedFileList]
    if not isinstance(originalNameList, list):
        originalNameList = [originalNameList]
    if len(changedFileList) != len(originalNameList):
        raise RuntimeError("undo_exclude_subproject_clang_tools needs the same number of changed filenames as original filenames.")
    for file, original in zip(reversed(changedFileList), reversed(originalNameList)):
        pathlib.Path(file).resolve().rename(original)
        changedFileList.pop()
        originalNameList.pop()

# The LLVM version of clang-tidy and clang-format used in CI. Other versions format and fix differently.
CLANG_VERSION = 21

def has_clang_version(path: str) -> bool:
    output = subprocess.run(f'"{path}" --version', shell=True, capture_output=True, text=True)
    return f'version {CLANG_VERSION}.' in output.stdout

def find_clang_tool(name: str, given: str = None, nextTo: str = None, checkVersion: bool = True) -> str:
    """
    Full path of the clang tool 'name' of version CLANG_VERSION. If 'given' (-clang-tidy-binary,
    -clang-format-binary), only that binary is accepted. Otherwise looks next to 'nextTo' (the
    clang-tidy found, e.g. in /usr/lib/llvm-21/bin), then for name-21 and name on the PATH.
    run-clang-tidy has no --version, so its version is not checked (checkVersion=False).
    Exits with an error if no fitting tool is found.
    """
    if given:
        candidates = [given]
    else:
        candidates = [str(pathlib.Path(nextTo).resolve().parent / name)] if nextTo else []
        candidates += [f'{name}-{CLANG_VERSION}', name]
    for candidate in candidates:
        path = shutil.which(candidate)
        if path and (not checkVersion or has_clang_version(path)):
            return path
    if given:
        problem = f"{given} is not {name} {CLANG_VERSION}" if shutil.which(given) else f"{given} not found"
    elif nextTo:
        problem = f"{name} {CLANG_VERSION} not found next to {nextTo} or on the PATH"
    else:
        problem = f"{name} {CLANG_VERSION} not found on the PATH (use -{name}-binary to give its path)"
    raise SystemExit(f"Error: {problem}. The sanitizer requires clang-tidy and clang-format {CLANG_VERSION}, as used in CI.")

def read_build_info() -> tuple[pathlib.Path, str]:
    """
    Get build directory and implicitly included libraries necessary for clang.
    The scripts/build_dir.txt file is created at CMake configuration time.
    """
    buildInfoFile = (pathlib.Path('scripts') / 'build_dir.txt').resolve()
    try:
        with open(buildInfoFile) as file:
            buildDir = pathlib.Path(file.readline().rstrip('\r\n')).resolve()
            includeLibs = file.readline().replace('--', '-')
    except FileNotFoundError:
        raise RuntimeError("scripts/build_dir.txt doesn't exist. Have you configured with CMake?")
    return buildDir, includeLibs

def curate_compile_commands(buildDir: pathlib.Path, folders):
    """
    Temporarily remove all compile objects not relative to the folders from the compile_commands.json file.
    Simply removing third party compile objects speeds up Clang-Tidy by a factor of ~5.
    """
    compileCommandsFile = buildDir / 'compile_commands.json'
    try:
        with open(compileCommandsFile) as file:
            compileCommands = json.load(file)
    except FileNotFoundError:
        raise RuntimeError(f"{str(compileCommandsFile)} doesn't exist in the build folder. Have you configured with CMake?")
    
    if isinstance(folders, str):
        folders = [folders]
    # Keep only compile commands for given folders
    compileCommandsNoThirdParty = []
    for folder in folders:
        folderPath = pathlib.Path(folder).resolve()
        compileCommandsNoThirdParty += [command for command in compileCommands if pathlib.Path(command['file']).resolve().is_relative_to(folderPath)]

    nvccFlags = re.compile(r' (\")?--[^ ]*')
    nonClangFlags = re.compile(r' -(Xcudafe|ccbin|forward-unknown-to-host|maxrregcount|rdc)[^ ]*')
    googleIncludes = re.compile('(-isystem)=([^ ]*?google)')
    for command in compileCommandsNoThirdParty:
        # Pry out nvcc compiler arguments (--nvcc-flags) and other stuff clang doesn't understand
        command['command'] = re.sub(nvccFlags, '', command['command'])
        command['command'] = re.sub(nonClangFlags, '', command['command'])
        # Explicitly convert googletest modules to space separated. Needed for newer cmake versions.
        command['command'] = re.sub(googleIncludes, r'\1 \2', command['command'])
    
    compileCommandsFile.rename(compileCommandsFile.with_stem('_full_compile_commands'))

    with open(compileCommandsFile, 'w', encoding='utf-8') as file:
        json.dump(compileCommandsNoThirdParty, file, indent=2)

def get_header_filter(folders) -> str:
    """
    Regex filter for clang-tidy to exclude third party headers
    """
    if isinstance(folders, str):
        folders = [folders]
    # Only fix headers from given folders
    filters = [str(pathlib.Path(folder).resolve()) for folder in folders]
    return "'(" + r"/.*|".join(filters) + r"/.*)\.H$'"

def restore_compile_commands(buildDir: pathlib.Path):
    compileCommandsFile = buildDir / 'compile_commands.json'
    compileCommandsFile.with_stem('_full_compile_commands').replace(compileCommandsFile)

# Argument comments added by the sanitizer: all bool literal arguments, and integer literal
# arguments of component and ghost cell parameters (mostly of AMReX functions), e.g.
# amrex::MultiFab::Copy(dst, src, /*srccomp=*/0, /*dstcomp=*/0, /*numcomp=*/1, /*nghost=*/0).
# Clang-Tidy proposes a comment for every bool and integer literal argument, and
# drop_unwanted_argument_comments() keeps only these. bugprone-argument-comment (.clang-tidy)
# then checks that existing comments match the parameter names.
# Components: scomp, dstComp, num_comp, ... but not comp (often a direction).
# Ghost cells: nghost, nGhost, src_nghost, ngrow, nGrow, ... but not growDir.
ARGUMENT_COMMENT_PARAMETERS = re.compile(r'[A-Za-z_]+[Cc]omps?|.*n_?[Gg]host.*|.*n_?[Gg]row.*|n[Vv]ar')

def write_sanitizer_tidy_config(buildDir: pathlib.Path) -> pathlib.Path:
    """
    .clang-tidy plus the options that make bugprone-argument-comment propose comments for bool and
    integer literal arguments. Not set in .clang-tidy itself, where editors would show a warning for
    every integer literal argument. Relies on CheckOptions being the last entry of .clang-tidy.
    """
    config = pathlib.Path('.clang-tidy').read_text().rstrip('\n')
    config += '\n  - { key: bugprone-argument-comment.CommentBoolLiterals, value: true }'
    config += '\n  - { key: bugprone-argument-comment.CommentIntegerLiterals, value: true }\n'
    configFile = buildDir / 'sanitizerClangTidy.yaml'
    configFile.write_text(config)
    return configFile

def drop_unwanted_argument_comments(fixesDir: pathlib.Path, yaml):
    """
    Removes the proposed argument comments for integer literals of parameters not matching
    ARGUMENT_COMMENT_PARAMETERS from the fixes exported by Clang-Tidy (one yaml file per translation
    unit). Comments for bool literals are kept. 'yaml' is the PyYAML module.
    """
    missingComment = re.compile(r"argument comment missing for literal argument '(\w+)'")
    sources = {}

    def is_wanted(diagnostic: dict) -> bool:
        message = diagnostic['DiagnosticMessage']
        match = missingComment.match(message['Message'])
        if not match:  # other checks, and argument comments not matching the parameter name
            return True
        path, offset = message['FilePath'], message['FileOffset']
        if path not in sources:
            sources[path] = pathlib.Path(path).read_bytes()
        isBoolLiteral = re.match(rb'(true|false)\b', sources[path][offset:offset + 6])
        return bool(isBoolLiteral) or bool(ARGUMENT_COMMENT_PARAMETERS.fullmatch(match[1]))

    for fixesFile in fixesDir.glob('*.yaml'):
        fixes = yaml.safe_load(fixesFile.read_text())
        if not fixes:  # clang-tidy writes an empty file for a translation unit without fixes
            continue
        fixes['Diagnostics'] = [diagnostic for diagnostic in fixes['Diagnostics'] if is_wanted(diagnostic)]
        fixesFile.write_text(yaml.safe_dump(fixes))

def gempic_run_clang_tidy(folders, clangTidy: str, runClangTidy: str, clangApplyReplacements: str):
    """
    Run Clang-Tidy and apply its fixes.
    Uses the compile_commands.json in the build directory to look for targets,
    and folders to exclude translation units not inside these folders.
    The compile_commands.json file, as well as the scripts/build_dir.txt file
    pointing to it, are created at cmake configuration time.
    The fixes are exported (one file per translation unit, which needs run-clang-tidy 18 or later),
    filtered by drop_unwanted_argument_comments() and then applied with clang-apply-replacements,
    which also removes the duplicate fixes in headers included by several translation units.
    """
    try:  # needed to filter the fixes
        import yaml
    except ImportError:
        raise SystemExit("Error: Clang-Tidy in the sanitizer requires PyYAML (pip install pyyaml, or the "
                         "python3-yaml package of the system).")
    buildDir, includeLibs = read_build_info()

    curate_compile_commands(buildDir, folders)

    headerFilter = get_header_filter(folders)
    print("Running Clang-Tidy ...")
    try:
        # The fixes go to an empty temporary directory, which is deleted afterwards (also after an error)
        with tempfile.TemporaryDirectory(dir=buildDir) as tmpDir:
            fixesDir = pathlib.Path(tmpDir)
            commandStr = (f'"{runClangTidy}" -clang-tidy-binary "{clangTidy}" -quiet {includeLibs} '
                          f'-config-file "{write_sanitizer_tidy_config(buildDir)}" -export-fixes "{fixesDir}" '
                          f'-p {str(buildDir)} -header-filter {headerFilter}')
            # Run Clang-Tidy on all files in folders
            # Start separate process because run-clang-tidy kills the entire process tree
            try: # Windows?
                clangTidyOut = subprocess.run(commandStr, shell=True, capture_output=True, text=True, creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
            except AttributeError: # Unrecognised command, meaning we're most likely on a POSIX system
                try: # POSIX
                    clangTidyOut = subprocess.run(commandStr, shell=True, start_new_session=True, capture_output=True, text=True)
                except TypeError:
                    warnings.warn("Interruptible Clang-tidy execution not possible -- don't try to interrupt ... ")
                    clangTidyOut = subprocess.run(commandStr, shell=True, capture_output=True, text=True)
            outfile = buildDir / 'tidyOutput.out'
            with open(outfile, 'w') as file:
                file.write(clangTidyOut.stdout)
            if clangTidyOut.returncode != 0:
                # Fail (in CI too): without fixes applied, the code would look clean
                print(clangTidyOut.stderr)
                raise SystemExit(f"Error: Clang-Tidy failed, see the messages above and '{str(outfile)}'.")
            print(f"Clang-Tidy ran succesfully. See '{str(outfile)}' for the output.")
            drop_unwanted_argument_comments(fixesDir, yaml)
            applyOut = subprocess.run(f'"{clangApplyReplacements}" "{fixesDir}"', shell=True, capture_output=True, text=True)
            if applyOut.returncode != 0:
                raise SystemExit(f"Error: clang-apply-replacements failed:\n{applyOut.stderr}")
    finally:
        restore_compile_commands(buildDir)

def fix_includes(file):
    """
    Enforces the include style:
    #include "GEMPIC_Library.H"
    for internal libraries (including "GEMPICX.H") and
    #include <otherstuff>
    for external libraries
    """
    correct_in_files('(^#include )"([^"]*)"', r'\1<\2>', file)
    correct_in_files(r'(^#include )<([^>]*GEMPIC[_X][^>]*\.H)>', r'\1"\2"', file)

def gempic_run_clang_format(folders, clangFormat: str):
    """
    Run Clang-Format, after fixing the include style.
    """
    print("Running Clang-Format ... ", end='')
    failedFiles = []
    for file in find_files(["*.cpp", "*.H", "*.H.in"], folders=folders):
        fix_includes(file)
        clangFormatOut = subprocess.run(f'"{clangFormat}" -i -style=file {file}', shell=True, capture_output=True, text=True)
        if clangFormatOut.returncode != 0:
            warnings.warn(clangFormatOut.stderr)
            failedFiles.append(str(file))
    if failedFiles:
        raise SystemExit("Error: Clang-Format failed for " + ", ".join(failedFiles))
    print("done.")

def interrupt_handler(signum, frame):
    """
    Interrupt signal handler that disables user interrupts during cleanup
    """
    print(" -- Script interrupted. Cleaning up ...", end='')

def main():
    parser=argparse.ArgumentParser(description="Cleanup script for GEMPIC that should be "
                                   f"independent of OS. Requires (run-)clang-tidy and clang-format {CLANG_VERSION} "
                                   "in path as well as Python 3.9+.")
    parser.add_argument('-forcemove', '-force-move', '--forceMove', action='store_true',
                        help='Git add files or create fake files to facilitate git move when fixing'
                        ' folder and file syntax. Fake files are automatically removed again.')
    parser.add_argument('-folders', '--folders', nargs='+', default=['Src', 'Testing', 'Examples'], metavar='FOLDER',
                        help='Folders to sanitize, (re)creating the folder list (default: %(default)s)')
    parser.add_argument('-add-folders', '--add-folders', nargs='+', action='extend', dest='folders',metavar='FOLDER',
                        help='Add folders to sanitize, extending the list of folders')
    parser.add_argument('-format', '-format-only', '--formatOnly', action='store_true',
                        help='Run only clang-format, not clang-tidy')
    parser.add_argument('-clang-tidy-binary', '--clang-tidy-binary', dest='clangTidyBinary', metavar='PATH',
                        help=f'clang-tidy {CLANG_VERSION} to use (default: clang-tidy-{CLANG_VERSION} or clang-tidy on the PATH)')
    parser.add_argument('-clang-format-binary', '--clang-format-binary', dest='clangFormatBinary', metavar='PATH',
                        help=f'clang-format {CLANG_VERSION} to use (default: clang-format-{CLANG_VERSION} or clang-format on the PATH)')
    args = parser.parse_args()

    initDir = pathlib.Path.cwd().resolve()
    if (initDir.stem == 'scripts'):
        os.chdir('..')
    # Find the tools before changing anything (exits if they are missing)
    clangFormat = find_clang_tool('clang-format', args.clangFormatBinary)
    if not args.formatOnly:
        clangTidy = find_clang_tool('clang-tidy', args.clangTidyBinary)
        runClangTidy = find_clang_tool('run-clang-tidy', nextTo=clangTidy, checkVersion=False)
        clangApplyReplacements = find_clang_tool('clang-apply-replacements', nextTo=clangTidy)
    originalNames, changedFiles = exclude_subproject_clang_tools('third_party')
    try:
        if not args.formatOnly:
            # In case you didn't care about case before, you do now.
            subprocess.run('git config --local core.ignorecase false', shell=True)

            fix_folders_syntax(args.folders, args.forceMove)
            fix_files_syntax(args.folders, args.forceMove)

            gempic_run_clang_tidy(args.folders, clangTidy, runClangTidy, clangApplyReplacements)

        gempic_run_clang_format(args.folders, clangFormat)
    except KeyboardInterrupt:
        print(" -- Script interrupted. Cleaning up ... ", end='')
    finally:
        # Interrupt signals to fool proof against several CTRL+C from impatient users
        try: # Interrupt signal in Windows
            signal.signal(signal.CTRL_C_EVENT, interrupt_handler)
        except AttributeError: # Interrupt signal in POSIX
            signal.signal(signal.SIGINT, interrupt_handler)

        # cleanup
        undo_exclude_subproject_clang_tools(changedFiles, originalNames)
        os.chdir(initDir)

        try: # Interrupt signal in Windows
            signal.signal(signal.CTRL_C_EVENT, signal.default_int_handler)
        except AttributeError: # Interrupt signal in POSIX
            signal.signal(signal.SIGINT, signal.default_int_handler)
        print("Script done.")

if __name__=='__main__':
    main()
