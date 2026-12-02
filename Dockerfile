FROM nvcr.io/nvidia/pytorch@sha256:f3b4a33fd60d5e0358287bb44d57e91eda45e8f1681fef1bfd6c969371417130
RUN python3 -c 'import sys; assert sys.version_info[:2] == (3, 12)' \
    && python3 -m venv /runtime
COPY config/requirements-linux-x86_64.lock /tmp/osdi-requirements.lock
RUN /runtime/bin/python -m pip install --no-cache-dir --no-deps -r /tmp/osdi-requirements.lock
